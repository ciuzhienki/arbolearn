//! Keep a batch of root statistics on one device and apply several readout rules.

use super::{Buffer, Client, CudaDevice, Error, HostColumn};
use crate::{TargetColumns, targets::Support};
use arbolearn::root::Rule;
use cubecl::prelude::*;
use std::borrow::Cow;

use super::fence;
mod kernel;
mod mean;
mod upload;
pub use upload::{CudaRootTargets, CudaRootValues, RootSlices, RootUpload};
mod staging;
pub use staging::RootStaging;
mod export;
pub use export::CudaMatrix;
mod joint;
mod search;
pub use joint::CudaDecisionBatch;
pub use search::{CudaActions, CudaForest};
mod traces;
pub use traces::{CudaActionSteps, CudaVTraceSteps, TraceUpload, VTraceUpload};
mod training;
pub use training::{CudaTrainingLabels, CudaTrainingMask, CudaTrainingSource};

#[cfg(test)]
mod tests;

/// Scores, optional visit counts, and reusable output space. A warp can reduce several short rows. This batch never runs a new simulation or changes a search tree.
pub struct CudaRootBatch {
    client: Client,
    actions: usize,
    min_eligible: usize,
    missing_visits: Option<usize>,
    flush_upload: bool,
    // A prepared snapshot may still own either output. A streaming
    // upload instead writes into caller-provided subranges.
    shared_outputs: bool,
    // The trace and preparation paths read the critic. Only policy allocation needs the optional selector.
    scores: Buffer,
    selector: Option<Buffer>,
    counts: Buffer,
    policy: Buffer,
    value: Buffer,
}

#[derive(Clone, Copy)]
enum Mean {
    Visits,
    Explore(f64),
    // Temperature zero shares mass across the tied maxima.
    Peak(f64),
}

impl Mean {
    // The one-pass epsilon formula needs a nonzero uniform component
    // on every eligible action. Subnormal parameters use the general kernel.
    fn for_rule(rule: Rule, width: usize) -> Option<Self> {
        match rule {
            Rule::Visits => Some(Self::Visits),
            Rule::EpsilonGreedy(0.) | Rule::Elite(1) => Some(Self::Peak(0.)),
            Rule::Boltzmann(t) => Some(Self::Peak(t)),
            Rule::EpsilonGreedy(e) if e >= f64::MIN_POSITIVE * width as f64 => {
                Some(Self::Explore(e))
            }
            _ => None,
        }
    }
}

impl CudaRootBatch {
    /// Upload the same row-major inputs as [`TargetColumns::from_scores`] to an available device. A missing count means one visit per eligible action. Masked scores may contain arbitrary padding.
    ///
    /// # Errors
    ///
    /// Rejects a malformed shape, an empty row, or a non-finite eligible score. The slot and thread offsets must fit in 32 bits. As for [`super::CudaTraceBatch`], a CUDA runtime and a valid device index are prerequisites.
    pub fn from_scores(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        device: usize,
    ) -> Result<Self, Error> {
        Self::upload(
            actions,
            Cow::Borrowed(scores),
            None,
            visits.map(Cow::Borrowed),
            eligible,
            device,
        )
    }

    /// As [`Self::from_scores`], consuming both input vectors. The runtime can retain these allocations through the upload. Masked padding is replaced in place.
    pub fn from_owned_scores(
        actions: usize,
        scores: Vec<f64>,
        visits: Option<Vec<u32>>,
        eligible: Option<&[bool]>,
        device: usize,
    ) -> Result<Self, Error> {
        Self::upload(
            actions,
            Cow::Owned(scores),
            None,
            visits.map(Cow::Owned),
            eligible,
            device,
        )
    }

    /// Upload one table for action selection and another for evaluation. Only one copy of the counts and mask is needed. A prepared trace stores the second table.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_scores`], including the same validation on eligible critic slots.
    pub fn from_owned_pair(
        actions: usize,
        scores: Vec<f64>,
        critic: Vec<f64>,
        visits: Option<Vec<u32>>,
        eligible: Option<&[bool]>,
        device: usize,
    ) -> Result<Self, Error> {
        Self::upload(
            actions,
            Cow::Owned(scores),
            Some(critic),
            visits.map(Cow::Owned),
            eligible,
            device,
        )
    }

    fn upload(
        actions: usize,
        scores: Cow<'_, [f64]>,
        mut critic: Option<Vec<f64>>,
        visits: Option<Cow<'_, [u32]>>,
        eligible: Option<&[bool]>,
        device: usize,
    ) -> Result<Self, Error> {
        // Reject an impossible upload before making a potentially large copy of borrowed input.
        let rows = crate::targets::dimensions(actions, &scores, visits.as_deref(), eligible)?;
        dimensions(rows, scores.len())?;
        let mut q = scores.into_owned();
        let support = Support::pack(
            actions,
            &mut q,
            critic.as_deref_mut(),
            visits.as_deref(),
            eligible,
        )?;
        let upload = RootUpload {
            actions,
            scores: q.into(),
            critic: critic.map(Into::into),
            visits: visits.map(|v| v.into_owned().into()),
            support,
        };
        Ok(upload.upload(device))
    }

    fn resident(
        client: Client,
        actions: usize,
        support: Support,
        scores: Buffer,
        counts: Buffer,
    ) -> Self {
        let value = Buffer::allocate::<f64>(&client, support.rows);
        Self::with_output(client, actions, support, scores, counts, value)
    }

    fn with_output(
        client: Client,
        actions: usize,
        support: Support,
        scores: Buffer,
        counts: Buffer,
        value: Buffer,
    ) -> Self {
        let Support {
            min_eligible,
            missing_visits,
            ..
        } = support;
        Self {
            actions,
            min_eligible,
            missing_visits,
            flush_upload: false,
            shared_outputs: false,
            scores,
            selector: None,
            counts,
            policy: Buffer::owned::<f64>(&client, Vec::new()),
            value,
            client,
        }
    }

    /// Apply a root rule, returning both policy and value on the host. Floating-point sums may differ from the serial CPU result in their low bits.
    pub fn run(&mut self, rule: Rule) -> Result<TargetColumns, Error> {
        let result = self.read(rule)?;
        Ok(TargetColumns {
            actions: self.actions,
            policy: result.policy.into_vec(),
            value: result.value.into_vec(),
        })
    }

    /// Return the completed host transfers directly. Each result owns its storage. Use [`Self::run`] for ordinary Rust vectors.
    pub fn read(&mut self, rule: Rule) -> Result<TargetColumns<HostColumn>, Error> {
        let (policy, value) = self.execute(rule, true)?;
        Ok(TargetColumns {
            actions: self.actions,
            policy: policy.ok_or(Error::Dimensions)?,
            value,
        })
    }

    /// Read only the expected Q of each row. Skip writing and transferring the probability matrix.
    pub fn values(&mut self, rule: Rule) -> Result<Vec<f64>, Error> {
        Ok(self.read_values(rule)?.into_vec())
    }

    /// Read just the expected scores in runtime-owned host storage.
    pub fn read_values(&mut self, rule: Rule) -> Result<HostColumn, Error> {
        Ok(self.execute(rule, false)?.1)
    }

    fn execute(
        &mut self,
        rule: Rule,
        full: bool,
    ) -> Result<(Option<HostColumn>, HostColumn), Error> {
        self.launch(rule, full)?;
        self.download(full)
    }

    fn launch(&mut self, rule: Rule, full: bool) -> Result<(), Error> {
        self.submit(self.requested(rule)?, full)
    }

    fn requested(&self, rule: Rule) -> Result<Rule, Error> {
        checked_rule(
            rule,
            self.min_eligible,
            self.missing_visits,
            self.counts.len > 0,
        )
    }

    fn retire_previous(&mut self) -> Result<(), Error> {
        if self.flush_upload {
            // Retire the preceding batch even when the runtime would group
            // many small uploads. Leave the current transfers in flight.
            crate::cuda::fence::flush(&self.client)?;
            self.flush_upload = false;
        }
        Ok(())
    }

    fn maximum(&mut self, order: Option<&Buffer>, full: bool) -> Result<(), Error> {
        debug_assert!(!full || order.is_none());
        self.retire_previous()?;
        let c = &self.client;
        kernel::maximum::launch(
            c,
            CubeCount::Static(self.value.len.div_ceil(4) as u32, 1, 1),
            CubeDim::new(c, 128),
            self.actions as u32,
            f64::NEG_INFINITY,
            self.selector.as_ref().unwrap_or(&self.scores).arg(),
            self.scores.arg(),
            order.unwrap_or(&self.counts).arg(),
            self.value.arg(),
            full.then(|| self.policy.arg()).into(),
            full || self.selector.is_some(),
            order.is_some(),
        );
        Ok(())
    }

    fn submit(&mut self, requested: Rule, full: bool) -> Result<(), Error> {
        let (mode, parameter, k) = crate::targets::parameters(requested)?;
        if self.shared_outputs {
            // A critic may share the policy after the original decision
            // batch is gone. Check each allocation, including on a read
            // that only needs values. Never recycle a live snapshot.
            if !self.policy.handle.can_mut() {
                let n = if full { self.scores.len } else { 0 };
                self.policy = if n == 0 {
                    Buffer::owned::<f64>(&self.client, Vec::new())
                } else {
                    Buffer::allocate::<f64>(&self.client, n)
                };
            }
            if !self.value.handle.can_mut() {
                self.value = Buffer::allocate::<f64>(&self.client, self.value.len);
            }
            self.shared_outputs = false;
        }
        if full && self.policy.len == 0 {
            self.policy = Buffer::allocate::<f64>(&self.client, self.scores.len);
        }
        if requested == Rule::Argmax
            || (!full
                && self.selector.is_none()
                && matches!(requested, Rule::EpsilonGreedy(0.) | Rule::Elite(1)))
        {
            return self.maximum(None, full);
        }
        self.retire_previous()?;
        let c = &self.client;
        let count = CubeCount::Static(self.value.len.div_ceil(4) as u32, 1, 1);
        let dim = CubeDim::new(c, 128);
        if let Some(mean) = Mean::for_rule(requested, self.actions) {
            self.average(mean, full, None, None);
            return Ok(());
        }
        let selector = self.selector.as_ref();
        let source = selector.unwrap_or(&self.scores);
        kernel::reduce::launch(
            c,
            count,
            dim,
            self.actions as u32,
            parameter,
            k,
            f64::MAX,
            u32::from(full),
            source.arg(),
            self.scores.arg(),
            self.policy.arg(),
            self.value.arg(),
            selector.is_some(),
            mode,
        );
        Ok(())
    }

    fn download(&self, full: bool) -> Result<(Option<HostColumn>, HostColumn), Error> {
        let c = &self.client;
        let mut outputs = vec![self.value.handle.clone()];
        if full {
            outputs.push(self.policy.handle.clone());
        }
        let mut columns = fence::read(c, outputs)?.into_iter();
        let value = checked_values(columns.next(), self.value.len)?;
        let policy = columns
            .next()
            .map(|b| HostColumn::new(b, self.scores.len))
            .transpose()?;
        Ok((policy, value))
    }
}

fn checked_rule(
    rule: Rule,
    width: usize,
    missing: Option<usize>,
    counted: bool,
) -> Result<Rule, Error> {
    rule.validate(width).map_err(|_| Error::Config)?;
    match (rule, missing) {
        // Unit visit counts give uniform exploration even with a mask.
        (Rule::Visits, _) if !counted => Ok(Rule::EpsilonGreedy(1.)),
        (Rule::Visits, Some(row)) => Err(Error::Root { row }),
        _ => Ok(rule),
    }
}

fn checked_values(bytes: Option<cubecl::bytes::Bytes>, len: usize) -> Result<HostColumn, Error> {
    let value = HostColumn::new(bytes.ok_or(Error::Dimensions)?, len)?;
    if let Some(row) = value.as_slice().iter().position(|v| !v.is_finite()) {
        return Err(Error::Numerical { row });
    }
    Ok(value)
}

// A warp starts at most 31 slots beyond the first. The final block rounds the number of lanes up to a multiple of 128.
fn dimensions(rows: usize, slots: usize) -> Result<(), Error> {
    if slots > (u32::MAX - 32) as usize || rows > (u32::MAX / 128 * 4) as usize {
        return Err(Error::Dimensions);
    }
    Ok(())
}
