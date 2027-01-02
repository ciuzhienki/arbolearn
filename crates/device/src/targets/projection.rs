//! Keep only the probabilities read by a trajectory. Each worker still validates every root.

use super::{Error, Rule};

#[derive(Clone, Copy)]
pub(super) enum Keep<'a> {
    Dense(usize),
    Values,
    Selected {
        starts: &'a [usize],
        slots: &'a [usize],
    },
}

impl Keep<'_> {
    pub(super) fn offset(self, row: usize) -> usize {
        match self {
            Self::Dense(actions) => row * actions,
            Self::Values => 0,
            Self::Selected { starts, .. } => starts.get(row).copied().unwrap_or(row),
        }
    }
}

/// Borrow a dense table of root evidence to derive training labels or correct a recorded path. The selector determines probabilities. An optional critic supplies the Q of every action and the expectation under that policy. Omit it to use one set of scores for both.
///
/// ```
/// use arbolearn::root::Rule;
/// use arbolearn_device::RootReadout;
/// let roots = RootReadout::new(2, &[1., 1., 0., 2.], Rule::Argmax)
///     .with_critic(&[-4., 12., 8., 6.]);
/// let labels = roots.targets()?;
/// assert_eq!(labels.policy, [1., 0., 0., 1.]);
/// assert_eq!(labels.value, [-4., 6.]);
/// # Ok::<(), arbolearn_device::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct RootReadout<'a> {
    pub actions: usize,
    /// Row-major selection scores. A mask can exclude arbitrary padding.
    pub scores: &'a [f64],
    /// Evaluation values in exactly the same slot order as the selector.
    pub critic: Option<&'a [f64]>,
    pub visits: Option<&'a [u32]>,
    pub eligible: Option<&'a [bool]>,
    pub rule: Rule,
    pub workers: usize,
}

pub(crate) struct Selected {
    pub value: Vec<f64>,
    probabilities: Vec<f64>,
    order: Order,
}

enum Order {
    Dense,
    Sequential,
    Gather(Vec<usize>),
}

/// A prepared table has one entry per slot. A one-shot projection can
/// store only the probabilities that the recording actually queries.
#[derive(Clone, Copy)]
pub(crate) enum Probabilities<'a> {
    Dense(&'a [f64]),
    Sequential(&'a [f64]),
    Gather(&'a [f64], &'a [usize]),
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn hint<T>(addr: Option<&T>) {
    if let Some(addr) = addr {
        // SAFETY: The cache hint points into a borrowed slice. An invalid
        // index is checked in the main loop independently of this hint.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{addr}]", addr=in(reg) addr, options(nostack,readonly,preserves_flags));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn hint<T>(addr: Option<&T>) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    if let Some(ptr) = addr {
        // SAFETY: The borrowed element is in bounds. SSE is part of
        // the x86-64 baseline. The hint does not change validation.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(ptr).cast()) }
    }
}

impl Probabilities<'_> {
    // A positive probability already certifies eligibility. Only
    // zero entries can represent either padding or a legal action.
    #[inline]
    pub(crate) fn legal(self, step: usize, slot: usize, eligible: Option<&[bool]>) -> Option<f64> {
        let p = self.at(step, slot)?;
        if p == 0. && eligible.is_some_and(|mask| mask.get(slot) != Some(&true)) {
            return None;
        }
        Some(p)
    }

    // A backward pass across time reads a different slot in each large
    // row. Request the cache lines needed by the next strip. A sentinel
    // or invalid input can only issue a superfluous hint within the table.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline]
    pub(crate) fn look_ahead(
        self,
        width: usize,
        critic: Option<&[f64]>,
        steps: std::ops::Range<usize>,
        index: impl Fn(usize) -> (usize, usize),
    ) {
        if width < 8 {
            return;
        }
        let dense = match self {
            Self::Dense(p) => Some(p),
            _ => None,
        };
        if dense.or(critic).is_none_or(|xs| xs.len() < 32768) {
            return;
        }
        for j in steps {
            let (id, action) = index(j);
            let slot = id.wrapping_mul(width).wrapping_add(action);
            if let Some(p) = dense {
                hint(p.get(slot));
            }
            if let Some(q) = critic {
                hint(q.get(slot));
            }
        }
    }

    #[inline]
    fn at(self, step: usize, slot: usize) -> Option<f64> {
        match self {
            Self::Dense(p) => p.get(slot),
            Self::Sequential(p) => p.get(step),
            Self::Gather(p, indices) => p.get(*indices.get(step)?),
        }
        .copied()
    }
}

impl Selected {
    pub(crate) fn policy(&self) -> Probabilities<'_> {
        let p = &self.probabilities;
        match &self.order {
            Order::Dense => Probabilities::Dense(p),
            Order::Sequential => Probabilities::Sequential(p),
            Order::Gather(indices) => Probabilities::Gather(p, indices),
        }
    }

    pub fn probability(&self, step: usize, slot: usize) -> Result<f64, Error> {
        self.policy().at(step, slot).ok_or(Error::Dimensions)
    }
}

impl<'a> RootReadout<'a> {
    /// Use one visit per action on one CPU worker. Set `eligible`, `visits`, or `workers` to use stored tree evidence or parallel evaluation. Shapes and scores are checked at use.
    pub fn new(actions: usize, scores: &'a [f64], rule: Rule) -> Self {
        Self {
            actions,
            scores,
            visits: None,
            eligible: None,
            critic: None,
            rule,
            workers: 1,
        }
    }

    /// Evaluate the policy using these action values. Masked actions remain absent. A legal recorded action keeps its own Q even when its target probability is zero.
    #[must_use]
    pub fn with_critic(mut self, critic: &'a [f64]) -> Self {
        self.critic = Some(critic);
        self
    }

    pub(crate) fn select(
        self,
        steps: usize,
        ids: Option<&[u32]>,
        slot: impl Fn(usize) -> usize,
    ) -> Result<Selected, Error> {
        let Self {
            scores, workers, ..
        } = self;
        let rows = self.rows()?;
        if ids.is_some_and(|roots| roots.len() != steps) || (ids.is_none() && steps != rows) {
            return Err(Error::Dimensions);
        }
        // A short matrix fits in cache. For repeated roots, the index arrays can cost more than the saved probabilities, particularly on one thread.
        let slots_per_step = scores.len() / steps.max(1);
        if scores.len() < 16_384
            || slots_per_step < 8
            || (workers == 1 && ids.is_some() && slots_per_step < 32)
        {
            let targets = self.targets()?;
            return Ok(Selected {
                value: targets.value,
                probabilities: targets.policy,
                order: Order::Dense,
            });
        }
        let (starts, slots, order) = if let Some(roots) = ids {
            grouped(rows, roots, slot)
        } else {
            (vec![], (0..steps).map(slot).collect(), Order::Sequential)
        };
        let mut probabilities = vec![0.; steps];
        let keep = Keep::Selected {
            starts: &starts,
            slots: &slots,
        };
        let value = self.calculate((&mut probabilities, keep))?;
        Ok(Selected {
            value,
            probabilities,
            order,
        })
    }
}

// Count requests per root, then bucket them into contiguous slices. A worker writing a range of roots owns the corresponding range of probabilities. Row and slot errors are reported by the caller only on live edges.
#[allow(clippy::indexing_slicing)]
fn grouped(
    rows: usize,
    roots: &[u32],
    slot: impl Fn(usize) -> usize,
) -> (Vec<usize>, Vec<usize>, Order) {
    let root = |id: u32| (id as usize).min(rows - 1);
    let mut starts = vec![0; rows + 1];
    for &id in roots {
        starts[root(id)] += 1;
    }
    let mut total = 0;
    for end in &mut starts {
        total += *end;
        *end = total;
    }
    let mut slots = vec![0; roots.len()];
    let mut indices = vec![0; roots.len()];
    for (i, &id) in roots.iter().enumerate() {
        let pos = &mut starts[root(id)];
        *pos -= 1;
        slots[*pos] = slot(i);
        indices[i] = *pos;
    }
    (starts, slots, Order::Gather(indices))
}
