//! Single-use inputs can be transferred before checking their contents.
//! Keep unvalidated device data private until all status words are read.

use super::*;
use crate::cuda::targets::Mean;
use cubecl::prelude::*;
mod payload;
#[cfg(test)]
mod transfer;

/// Borrowed, row-major scores with optional columns for a CUDA readout.
/// Column lengths must agree. Only the supplied readers access the source
/// elements. No references to their storage escape either submission method.
pub struct RootSlices<'a, Q = f64, N = u32, M = u8> {
    /// Number of slots per root.
    pub actions: usize,
    /// Selection scores, also used for evaluation when `critic` is absent.
    pub scores: &'a [Q],
    /// Optional evaluation scores.
    pub critic: Option<&'a [Q]>,
    /// Optional visit counts. Each slot defaults to one visit.
    pub visits: Option<&'a [N]>,
    /// Optional eligibility. Nonzero mask bytes mean eligible.
    pub mask: Option<&'a [M]>,
}

impl<Q, N, M> RootSlices<'_, Q, N, M> {
    /// Snapshot in blocks of at most `block_rows`, queue validation and
    /// reduce on the staging device. Each reader runs once per element of
    /// its column. Call [`CudaRootValues::read`] to finish and check errors.
    ///
    /// # Errors
    ///
    /// Requires a CUDA device, matching positive dimensions, a nonzero
    /// block size and a valid rule. Returns submission errors. Eligibility,
    /// visit support and finite scores are checked before returning values.
    pub fn submit(
        &self,
        staging: &RootStaging,
        block_rows: usize,
        rule: Rule,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<CudaRootValues, Error> {
        self.enqueue::<false, true>(staging, block_rows, rule, score, count, mask)
            .map(|(values, _)| values)
    }

    /// Snapshot the columns as in [`Self::submit`] and queue both a
    /// row-major policy and its expected value. Only the two outputs and
    /// one status word per row span all blocks. Input storage can be
    /// released as soon as this method returns.
    ///
    /// # Errors
    ///
    /// Requires a valid shape, block size, device and rule. Content errors
    /// may be deferred until [`CudaRootTargets::read`].
    pub fn submit_targets(
        &self,
        staging: &RootStaging,
        block_rows: usize,
        rule: Rule,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<CudaRootTargets, Error> {
        let (values, policy) =
            self.enqueue::<true, true>(staging, block_rows, rule, score, count, mask)?;
        Ok(CudaRootTargets {
            actions: self.actions,
            values,
            policy: policy.ok_or(Error::Dimensions)?,
        })
    }

    fn enqueue<const FULL: bool, const HOST: bool>(
        &self,
        staging: &RootStaging,
        block_rows: usize,
        rule: Rule,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<(CudaRootValues, Option<Buffer>), Error> {
        let actions = self.actions;
        let slots = self.scores.len();
        let rows = crate::targets::shape(actions, slots, None, self.mask.map(<[_]>::len))?;
        if self.critic.is_some_and(|c| c.len() != slots)
            || self.visits.is_some_and(|v| v.len() != slots)
        {
            return Err(Error::Dimensions);
        }
        check_table(actions, rows, block_rows)?;
        let rule = super::super::super::checked_rule(rule, actions, None, self.visits.is_some())?;
        let device = staging.device();
        let buffers = || {
            let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
            let output = Buffer::allocate::<f64>(&client, rows);
            (client, output)
        };
        #[cfg(target_arch = "x86_64")]
        if HOST
            && !FULL
            && let Some(stream) = super::lanes::Stream::new(self, rule, block_rows)
        {
            let (client, output) = buffers();
            return stream
                .submit(staging, client, output, score, count, mask)
                .map(|v| (v, None));
        }
        // Stream unmodified columns to the combined validation and
        // reduction kernel. A separate host mask pass costs an extra
        // sweep over the wide softmax inputs.
        let (client, output) = buffers();
        let policy = FULL.then(|| Buffer::allocate::<f64>(&client, slots));
        let status = Buffer::allocate::<u32>(&client, rows);

        for first in (0..rows).step_by(block_rows) {
            let end = first.saturating_add(block_rows).min(rows);
            let range = first * actions..end * actions;
            let compact = matches!(rule, Rule::Visits | Rule::EpsilonGreedy(1.));
            let paired = self.critic.is_some() && !compact;
            let data = payload::Block::new(staging, &client, range);
            let [scores, critic, visits, flags] = data.send(self, paired, &score, &count, &mask)?;
            if rows <= block_rows {
                // As for a resident batch, retire any preceding pinned
                // uploads even when there is only one block to submit.
                crate::cuda::fence::flush(&client)?;
            }
            let n = end - first;
            let required = if let Rule::Elite(k) = rule { k } else { 1 };
            let errors = status.section::<u32>(first, n)?;
            let mean = Mean::for_rule(rule, actions);
            if mean.is_none() {
                validate::launch(
                    &client,
                    CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                    CubeDim::new(&client, 128),
                    actions as u32,
                    required as u32,
                    f64::MAX,
                    f64::NEG_INFINITY,
                    scores.arg(),
                    critic.arg(),
                    flags.arg(),
                    errors.arg(),
                    paired,
                    self.mask.is_some(),
                );
            }
            let (values, selector) = if paired {
                (critic, Some(scores))
            } else {
                (scores, None)
            };
            let mut batch = CudaRootBatch::with_output(
                client.clone(),
                actions,
                Support {
                    rows: n,
                    min_eligible: required,
                    missing_visits: None,
                },
                values,
                visits,
                output.section::<f64>(first, n)?,
            );
            batch.selector = selector;
            if let Some(p) = &policy {
                batch.policy = p.section::<f64>(first * actions, n * actions)?;
            }
            if let Some(mean) = mean {
                batch.average(mean, FULL, self.mask.map(|_| &flags), Some(&errors));
            } else {
                // Invalid rows have already been replaced by safe input for
                // the ordinary kernels. Their results are never published.
                batch.submit(rule, FULL)?;
            }
            if end < rows {
                crate::cuda::fence::flush(&client)?;
            }
        }
        Ok((
            CudaRootValues {
                client,
                output,
                status: Some((status, Validation::Input)),
            },
            policy,
        ))
    }
}

/// Pending policy and expected values from [`RootSlices::submit_targets`].
/// The columns remain private until every block has passed validation.
#[must_use = "read the targets to check deferred validation and device errors"]
pub struct CudaRootTargets {
    actions: usize,
    values: CudaRootValues,
    policy: Buffer,
}

impl CudaRootTargets {
    /// Transfer both outputs and validate them in a single read.
    ///
    /// # Errors
    ///
    /// Reports submission and reduction errors as for [`CudaRootValues::read`].
    pub fn read(self) -> Result<crate::TargetColumns<HostColumn>, Error> {
        let (value, policy) = self.values.download(Some(self.policy))?;
        Ok(crate::TargetColumns {
            actions: self.actions,
            policy: policy.ok_or(Error::Dimensions)?,
            value,
        })
    }
}

pub(super) fn check(bytes: &[u8], rows: usize) -> Result<(), Error> {
    let status = bytemuck::try_cast_slice::<_, u32>(bytes).map_err(|_| Error::Dimensions)?;
    if status.len() != rows {
        return Err(Error::Dimensions);
    }
    for (row, code) in status.iter().copied().enumerate() {
        match code {
            0 => (),
            1 => return Err(Error::Numerical { row }),
            2 => return Err(Error::Root { row }),
            3 => return Err(Error::Config),
            _ => return Err(Error::Dimensions),
        }
    }
    Ok(())
}

#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
#[cube(launch)]
fn validate(
    width: u32,
    required: u32,
    limit: f64,
    pad: f64,
    scores: &mut [f64],
    critic: &mut [f64],
    mask: &[u8],
    status: &mut [u32],
    #[comptime] paired: bool,
    #[comptime] masked: bool,
) {
    let row = ABSOLUTE_POS / 32;
    if row < status.len() {
        let start = row * width as usize + UNIT_POS_PLANE as usize;
        let end = (row + 1) * width as usize;
        let mut invalid = 0u32;
        let mut live = 0u32;
        let mut i = start;
        while i < end {
            let mut on = true;
            if masked {
                on = mask[i] != 0u8;
            }
            if on {
                live += 1;
                let x = scores[i];
                let y = if paired { critic[i] } else { x };
                if !(x.abs() <= limit && y.abs() <= limit) {
                    invalid = 1;
                }
            } else {
                scores[i] = pad;
                if paired {
                    critic[i] = pad;
                }
            }
            i += 32;
        }
        let bad = plane_max(invalid);
        let eligible = plane_sum(live);
        let mut code = 0u32;
        if bad != 0 {
            code = 1;
        } else if eligible == 0 {
            code = 2;
        } else if eligible < required {
            code = 3;
        }
        if UNIT_POS_PLANE == 0 {
            status[row] = code;
        }
        // Keep the subsequent rank selection bounded, including when
        // there are too few live actions to select the kth one.
        if code != 0 {
            i = start;
            while i < end {
                scores[i] = 0.;
                if paired {
                    critic[i] = 0.;
                }
                i += 32;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests;
