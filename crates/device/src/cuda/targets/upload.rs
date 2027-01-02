//! Capture foreign scalar buffers while they can be read, then release them before uploading.

mod blocks;
pub use blocks::{CudaRootTargets, CudaRootValues, RootSlices};
mod maxima;
mod pair;
#[cfg(target_arch = "x86_64")]
mod wide;

use super::{
    Buffer, CudaDevice, CudaRootBatch, Error, Support, dimensions,
    staging::{Column, RootStaging},
};

/// Validated host inputs for a [`CudaRootBatch`]. Useful when the source data requires a lock, a different scalar type, or a foreign runtime. The snapshot holds no references to the inputs.
pub struct RootUpload {
    pub(super) actions: usize,
    pub(super) scores: Column<f64>,
    pub(super) critic: Option<Column<f64>>,
    pub(super) visits: Option<Column<u32>>,
    pub(super) support: Support,
}

impl RootUpload {
    /// Read each score and mask entry once, writing directly to the upload buffer. A disabled slot can contain arbitrary padding. The count vector can be omitted when every active action should count as one visit.
    ///
    /// # Errors
    ///
    /// Requires matching nonempty rectangular buffers, addressable on the device, and at least one eligible action per row. All eligible scores must be finite, including those with no visits.
    pub fn masked<Q, M>(
        actions: usize,
        scores: &[Q],
        mask: &[M],
        visits: Option<Vec<u32>>,
        read_score: impl Fn(&Q) -> f64,
        read_mask: impl Fn(&M) -> bool,
    ) -> Result<Self, Error> {
        Self::capture(actions, scores, mask, visits, read_score, read_mask, None)
    }

    pub(super) fn capture<Q, M>(
        actions: usize,
        scores: &[Q],
        mask: &[M],
        visits: Option<Vec<u32>>,
        read_score: impl Fn(&Q) -> f64,
        read_mask: impl Fn(&M) -> bool,
        staging: Option<&RootStaging>,
    ) -> Result<Self, Error> {
        let rows =
            crate::targets::shape(actions, scores.len(), visits.as_deref(), Some(mask.len()))?;
        dimensions(rows, scores.len())?;
        let mut packed = Column::reserve(scores.len(), staging);
        let output = packed.writable()?;
        let min_eligible = pack(actions, scores, mask, output, read_score, read_mask)?;
        let missing_visits = visits
            .as_deref()
            .and_then(|ns| missing(actions, output, ns));
        Ok(Self {
            actions,
            scores: packed,
            critic: None,
            visits: visits.map(Column::from),
            support: Support {
                rows,
                min_eligible,
                missing_visits,
            },
        })
    }

    /// Choose with the original scores and evaluate using a second matrix. Apply the original eligibility mask to the critic too.
    ///
    /// # Errors
    ///
    /// Requires the same length and finite values at all eligible slots.
    pub fn with_critic(mut self, mut critic: Vec<f64>) -> Result<Self, Error> {
        let scores = self.scores.values()?;
        if critic.len() != scores.len() {
            return Err(Error::Dimensions);
        }
        for (i, (q, &score)) in critic.iter_mut().zip(scores).enumerate() {
            if score == f64::NEG_INFINITY {
                *q = f64::NEG_INFINITY;
            } else if !q.is_finite() {
                return Err(Error::Numerical {
                    row: i / self.actions,
                });
            }
        }
        self.critic = Some(critic.into());
        Ok(self)
    }

    /// Read a foreign critic into owned storage, reusing [`RootStaging`] when available.
    /// Read each entry once and discard disabled positions.
    ///
    /// # Errors
    ///
    /// As for [`Self::with_critic`].
    pub fn with_critic_from<Q>(
        mut self,
        critic: &[Q],
        read: impl Fn(&Q) -> f64,
    ) -> Result<Self, Error> {
        let scores = self.scores.values()?;
        if critic.len() != scores.len() {
            return Err(Error::Dimensions);
        }
        let mut values = Column::reserve(scores.len(), self.scores.staging());
        pack(
            self.actions,
            critic,
            scores,
            values.writable()?,
            read,
            |&x| x != f64::NEG_INFINITY,
        )?;
        self.critic = Some(values);
        Ok(self)
    }

    /// Replace visits from a foreign buffer, reading each entry once.
    /// A row without eligible visits is still valid for score-based rules.
    ///
    /// # Errors
    ///
    /// The length must match the scores.
    pub fn with_visits_from<N>(
        mut self,
        counts: &[N],
        read: impl Fn(&N) -> u32,
    ) -> Result<Self, Error> {
        let scores = self.scores.values()?;
        if counts.len() != scores.len() {
            return Err(Error::Dimensions);
        }
        // Prefer keeping both large score buffers over repeatedly evicting
        // one to make room for a smaller count buffer in the same call.
        let staging = self
            .scores
            .staging()
            .filter(|s| s.fits_columns(scores.len(), self.critic.is_some()));
        let mut visits = Column::reserve(counts.len(), staging);
        let ns = visits.writable()?;
        for (slot, n) in ns.iter_mut().zip(counts) {
            *slot = read(n);
        }
        self.support.missing_visits = missing(self.actions, scores, ns);
        self.visits = Some(visits);
        Ok(self)
    }

    /// Transfer ownership of the buffers to the runtime. As for [`CudaRootBatch::from_scores`], use an available CUDA device.
    pub fn upload(self, device: usize) -> CudaRootBatch {
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let output = Buffer::allocate::<f64>(&client, self.support.rows);
        self.send_to(client, device, output)
    }

    fn send_to(self, client: super::Client, device: usize, output: Buffer) -> CudaRootBatch {
        let staged = self.scores.staging().is_some();
        let scores = self.scores.send(&client, device);
        let (values, selector) = match self.critic {
            Some(q) => (q.send(&client, device), Some(scores)),
            None => (scores, None),
        };
        let counts = match self.visits {
            Some(ns) => ns.send(&client, device),
            None => Buffer::owned::<u32>(&client, Vec::new()),
        };
        let mut result =
            CudaRootBatch::with_output(client, self.actions, self.support, values, counts, output);
        result.selector = selector;
        result.flush_upload = staged;
        result
    }
}

fn missing(actions: usize, scores: &[f64], counts: &[u32]) -> Option<usize> {
    counts
        .chunks_exact(actions)
        .zip(scores.chunks_exact(actions))
        .position(|(nv, q)| !nv.iter().zip(q).any(|(&n, x)| n > 0 && x.is_finite()))
}

fn pack<Q, M>(
    actions: usize,
    scores: &[Q],
    mask: &[M],
    output: &mut [f64],
    read_score: impl Fn(&Q) -> f64,
    read_mask: impl Fn(&M) -> bool,
) -> Result<usize, Error> {
    #[cfg(target_arch = "x86_64")]
    if scores.len() >= 16384 && wide::can_pack() {
        // SAFETY: can_pack() checks every required extension.
        return unsafe { wide::masked(actions, scores, mask, output, read_score, read_mask) };
    }
    #[cfg(target_arch = "x86_64")]
    if scores.len() >= 16384 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: The only required extension was detected above. The
        // specialized loop uses exactly the same checked slices and readers.
        return unsafe { wide(actions, scores, mask, output, read_score, read_mask) };
    }
    pack_rows(actions, scores, mask, output, read_score, read_mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn wide<Q, M>(
    actions: usize,
    scores: &[Q],
    mask: &[M],
    output: &mut [f64],
    read_score: impl Fn(&Q) -> f64,
    read_mask: impl Fn(&M) -> bool,
) -> Result<usize, Error> {
    pack_rows(actions, scores, mask, output, read_score, read_mask)
}

#[inline(always)]
fn pack_rows<Q, M>(
    actions: usize,
    scores: &[Q],
    mask: &[M],
    output: &mut [f64],
    read_score: impl Fn(&Q) -> f64,
    read_mask: impl Fn(&M) -> bool,
) -> Result<usize, Error> {
    let mut min_eligible = actions;
    for (i, ((row, flags), dest)) in scores
        .chunks_exact(actions)
        .zip(mask.chunks_exact(actions))
        .zip(output.chunks_exact_mut(actions))
        .enumerate()
    {
        let entries = row
            .iter()
            .zip(flags)
            .zip(dest.iter_mut())
            .map(|((q, m), slot)| {
                let on = read_mask(m);
                let v = read_score(q);
                *slot = std::hint::select_unpredictable(on, v, f64::NEG_INFINITY);
                (on, v)
            });
        min_eligible = min_eligible.min(Support::masked_row(i, entries)?);
    }
    Ok(min_eligible)
}
