//! Retain the observed transitions independently of action scores.

use super::{Error, TraceSteps};
use crate::{DecisionBatch, returns::Slots};

/// Immutable inputs to Tree Backup or Retrace. Create with
/// [`crate::DecisionBatch::record_actions`]. Policy probabilities, successor
/// values and action values are all looked up again for each snapshot.
#[derive(Clone, Debug)]
pub struct ActionSteps {
    lanes: usize,
    rewards: Vec<f64>,
    discounts: Vec<f64>,
    successors: Option<Vec<u32>>,
    next_actions: Vec<i32>,
    behavior: Option<Vec<f64>>,
    slots: Option<Slots>,
}

impl Slots {
    fn actions(path: TraceSteps<'_>, rows: usize, width: usize) -> Option<Self> {
        let n = path.next_actions.len();
        if n < 1024 || path.lanes < 16 || rows.checked_mul(width)? > u32::MAX as usize {
            return None;
        }
        let mut offsets = Vec::with_capacity(n);
        for (i, &action) in path.next_actions.iter().enumerate() {
            let d = *path.discounts.get(i)?;
            if !(0. ..=1.).contains(&d) || !path.rewards.get(i)?.is_finite() {
                return None;
            }
            if d == 0. {
                offsets.push(u32::MAX);
                continue;
            }
            let id = match path.successors {
                Some(ids) => *ids.get(i)? as usize,
                None => i,
            };
            if id >= rows {
                return None;
            }
            if action == -1 {
                offsets.push(u32::MAX);
                continue;
            }
            if action as usize >= width {
                return None;
            }
            if let Some(mu) = path.behavior {
                let b = *mu.get(i)?;
                if !(b > 0. && b <= 1.) {
                    return None;
                }
            }
            offsets.push((id * width + action as usize) as u32);
        }
        Some(Self {
            rows,
            width,
            offsets,
        })
    }
}

impl ActionSteps {
    pub(crate) fn capture(steps: TraceSteps<'_>, rows: usize, width: usize) -> Result<Self, Error> {
        steps.check_layout(rows)?;
        Ok(Self {
            slots: Slots::actions(steps, rows, width),
            lanes: steps.lanes,
            rewards: steps.rewards.to_vec(),
            discounts: steps.discounts.to_vec(),
            successors: steps.successors.map(<[_]>::to_vec),
            next_actions: steps.next_actions.to_vec(),
            behavior: steps.behavior.map(<[_]>::to_vec),
        })
    }

    /// Evaluate this recording against the current policy and critic.
    /// Reuse checked slot offsets for compatible tables. A cut or zero
    /// discount never reads the unused action or behavior probability.
    ///
    /// # Errors
    ///
    /// As for [`DecisionBatch::action_returns`] on [`Self::as_steps`].
    pub fn returns(
        &self,
        batch: &DecisionBatch<impl AsRef<[f64]>>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        let slots = self.slots.as_ref().and_then(|s| s.for_batch(batch, 1));
        batch.scan_actions(self.as_steps(), gamma, lambda, workers, slots)
    }

    /// Time steps and physical lanes. There is one fewer step in the
    /// action and behavior columns because the final row bootstraps.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rewards.len() / self.lanes, self.lanes)
    }

    /// Borrow the recording without allocating or freezing the target policy.
    #[must_use]
    pub fn as_steps(&self) -> TraceSteps<'_> {
        TraceSteps {
            lanes: self.lanes,
            rewards: &self.rewards,
            discounts: &self.discounts,
            successors: self.successors.as_deref(),
            next_actions: &self.next_actions,
            behavior: self.behavior.as_deref(),
        }
    }
}
