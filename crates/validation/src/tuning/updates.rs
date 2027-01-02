//! Local proposals for a bounded block of replay updates.
use std::num::NonZeroUsize;

/// A finite intervention between two collection or evaluation decisions.
///
/// Each action spends `steps * batch_size` replay draws. `refresh` copies
/// the online model to the target **after each step** in this block. `reanalyze`
/// requests fresh labels for the block. A candidate can also use neither.
/// The caller decides the work cap and which operations its learner
/// supports. A teacher query is additional work and must be budgeted
/// separately when comparing interventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Updates {
    pub rate: f64,
    pub batch_size: NonZeroUsize,
    pub steps: NonZeroUsize,
    pub refresh: bool,
    pub reanalyze: bool,
}

impl Updates {
    /// Start with the learner's ordinary rate, equally splitting the log
    /// draw budget between batch size and step count. Clamps the batch
    /// to what fits. A tabular step size and a neural learning rate need
    /// not start at the same scale.
    #[must_use]
    pub fn start(rate: f64, draws: NonZeroUsize, max_batch: NonZeroUsize) -> Option<Self> {
        let batch_size = NonZeroUsize::new(draws.get().isqrt())?.min(max_batch);
        (rate.is_finite() && rate > 0.).then_some(Self {
            rate,
            batch_size,
            steps: NonZeroUsize::new(draws.get() / batch_size)?,
            refresh: true,
            reanalyze: false,
        })
    }

    /// Keep the current action first, then vary one decision at a time.
    /// Batch changes use exactly as many draws as the clamped action.
    /// Skip widths that would need a partial final batch. A change in
    /// steps varies the replay ratio at fixed collection volume. Retain
    /// the winning action as the center of the next search. Filter out
    /// unsupported proposals, such as a rate above one for table updates.
    ///
    /// Invalid rates produce no actions. Shrinking resource caps clamp
    /// the current action before generating alternatives. Every returned
    /// block fits both limits, including at `usize::MAX`.
    #[must_use]
    pub fn candidates(self, draws: NonZeroUsize, max_batch: NonZeroUsize) -> Vec<Self> {
        if !self.rate.is_finite() || self.rate <= 0. {
            return Vec::new();
        }
        let cap = draws.min(max_batch);
        let batch_size = self.batch_size.min(cap);
        let max_steps = draws.get() / batch_size;
        let steps = self
            .steps
            .min(NonZeroUsize::new(max_steps).unwrap_or(NonZeroUsize::MIN));
        let base = Self {
            batch_size,
            steps,
            ..self
        };
        let mut choices = Vec::with_capacity(9);
        choices.push(base);
        for rate in [self.rate * 0.5, self.rate * 2.] {
            if rate.is_finite() && rate > 0. && rate != self.rate {
                choices.push(Self { rate, ..base });
            }
        }
        let work = batch_size.get() * steps.get();
        for size in [
            batch_size.get() / 2,
            batch_size.get().saturating_mul(2).min(cap.get()),
        ] {
            if size != batch_size.get()
                && let Some(size) = NonZeroUsize::new(size)
                && work.is_multiple_of(size.get())
                && let Some(count) = NonZeroUsize::new(work / size)
            {
                choices.push(Self {
                    batch_size: size,
                    steps: count,
                    ..base
                });
            }
        }
        for count in [
            steps.get() / 2,
            steps.get().saturating_mul(2).min(max_steps),
        ] {
            if count != steps.get()
                && let Some(steps) = NonZeroUsize::new(count)
            {
                choices.push(Self { steps, ..base });
            }
        }
        choices.push(Self {
            refresh: !base.refresh,
            ..base
        });
        choices.push(Self {
            reanalyze: !base.reanalyze,
            ..base
        });
        choices
    }
}
