//! Assemble time-major traces from the same action scores used to make decisions.

use super::{TraceBatch, columns::clipped, dimensions};
use crate::{Error, RootScores, targets};
use arbolearn::root::Rule;

mod direct;
mod recording;
pub use recording::ActionSteps;

/// Recorded edges and references to the **next** decisions. Attach these to a search snapshot or a matrix of one-step scores. Every decision can be reused by several edges. The policy expectation, action Q and target probability come from the same row.
///
/// [`Self::rewards`] and [`Self::discounts`] have shape `[steps, lanes]` before gamma. At a terminal set discount to zero. The last step in each lane bootstraps without taking another action. At an internal time limit use a live discount and action `-1`, pointing to the final observation before reset.
///
/// ```
/// use arbolearn::root::Rule;
/// use arbolearn_device::TraceSteps;
///
/// let steps = TraceSteps {
///     lanes: 1, rewards: &[1., 4.], discounts: &[1., 0.],
///     successors: Some(&[0, 0]), next_actions: &[1], behavior: None,
/// };
/// let batch = steps.from_scores(2, &[2., 6.], None, None, Rule::Visits, 1)?;
/// // V=4. The recorded action has Q=6 and probability 1/2.
/// assert_eq!(batch.run(1., 1.)?, [4., 4.]);
/// # Ok::<(), arbolearn_device::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct TraceSteps<'a> {
    pub lanes: usize,
    pub rewards: &'a [f64],
    pub discounts: &'a [f64],
    /// Row index of each successor observation, shape `[steps, lanes]`. Omit for one row per transition in time order. A zero discount ignores the index.
    pub successors: Option<&'a [u32]>,
    /// Slot taken at the successor, shape `[steps - 1, lanes]`. Use `-1` to cut and bootstrap. A closed edge ignores this entry.
    pub next_actions: &'a [i32],
    /// Probability of that slot at collection time, same shape as [`Self::next_actions`]. Omit for Tree Backup. Supply for Retrace.
    pub behavior: Option<&'a [f64]>,
}

impl TraceSteps<'_> {
    /// Reuse search evidence. A recorded slot must have been visited, even when a greedy target gives it zero probability.
    pub fn from_search(
        self,
        roots: &RootScores,
        rule: Rule,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.from_scores(
            roots.actions,
            &roots.scores,
            Some(&roots.visits),
            Some(&roots.eligible),
            rule,
            workers,
        )
    }

    /// As [`Self::from_search`] for external tables. Eligibility is independent of visits. Validate all supplied roots as in [`crate::TargetColumns::from_scores_parallel`].
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes and rules, an unknown live successor or action, and missing behavior support for a recorded action. Transition errors identify the entering edge in flat time order.
    pub fn from_scores(
        self,
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.from_roots(targets::RootReadout {
            actions,
            scores,
            visits,
            eligible,
            rule,
            workers,
            critic: None,
        })
    }

    /// As [`Self::from_scores`], with an optional independent critic. At a recorded slot use its critic Q even when the target policy assigns it zero mass.
    ///
    /// # Errors
    ///
    /// Checks the roots as in [`crate::RootReadout::targets`] and the trajectory as in [`Self::from_scores`].
    pub fn from_roots(self, table: targets::RootReadout<'_>) -> Result<TraceBatch, Error> {
        let targets = self.select(table)?;
        self.attach(
            table.actions,
            table.critic.unwrap_or(table.scores),
            table.eligible,
            &targets.value,
            table.workers,
            |row, slot| targets.probability(row, slot),
        )
    }

    fn select(self, table: targets::RootReadout<'_>) -> Result<targets::Selected, Error> {
        self.check_layout(table.rows()?)?;
        table.select(self.rewards.len(), self.successors, |i| {
            self.next_actions.get(i).copied().unwrap_or(-1) as usize
        })
    }

    pub(crate) fn attach_prepared(
        self,
        labels: &crate::VectorTargets<impl AsRef<[f64]>>,
        scores: &[f64],
        eligible: Option<&[bool]>,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.check_layout(labels.value.as_ref().len())?;
        let policy = labels.policy.as_ref();
        self.attach(
            labels.actions,
            scores,
            eligible,
            labels.value.as_ref(),
            workers,
            |_, slot| policy.get(slot).copied().ok_or(Error::Dimensions),
        )
    }

    fn attach(
        self,
        actions: usize,
        scores: &[f64],
        eligible: Option<&[bool]>,
        values: &[f64],
        workers: usize,
        probability: impl Fn(usize, usize) -> Result<f64, Error> + Sync,
    ) -> Result<TraceBatch, Error> {
        let rows = values.len();
        let workers = super::gather_workers(workers, scores.len(), self.rewards.len());
        let data = self.assemble::<false>(rows, actions, workers, |row, id, action| {
            let value = *values.get(id).ok_or(Error::Dimensions)?;
            let Some((a, mu)) = action else {
                return Ok([value, 0., 0.]);
            };
            let slot = id * actions + a;
            if eligible.is_some_and(|mask| mask.get(slot) != Some(&true)) {
                return Err(Error::Transition { row });
            }
            let p = probability(row, slot)?;
            let weight = clipped(p, mu);
            let q = if weight > 0. {
                *scores.get(slot).ok_or(Error::Dimensions)?
            } else {
                0.
            };
            Ok([value, q, weight])
        })?;
        Ok(TraceBatch::dense(self.lanes, self.rewards.len(), data))
    }

    fn check_layout(self, rows: usize) -> Result<(), Error> {
        let n = self.rewards.len();
        dimensions(n, self.lanes)?;
        let m = n - self.lanes;
        if rows > u32::MAX as usize
            || self.discounts.len() != n
            || self.successors.map_or(rows != n, |ids| ids.len() != n)
            || self.next_actions.len() != m
            || self.behavior.is_some_and(|mu| mu.len() != m)
        {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    // CUDA uses these three columns for indices until the device lookup. The 32-bit indices are exact in f64. A zero behavior field marks a cut.
    #[cfg(feature = "cuda")]
    pub(crate) fn inputs(self, rows: usize, actions: usize) -> Result<Vec<f64>, Error> {
        self.check_layout(rows)?;
        self.assemble::<true>(rows, actions, 1, |_, id, action| {
            let (a, mu) = action.unwrap_or_default();
            Ok([id as f64, a as f64, mu])
        })
    }

    // Validate and resolve a transition in the same pass. The CPU stores values, Q, and coefficients directly. Both paths skip closed edges before looking up any index.
    fn assemble<const UPLOAD: bool>(
        self,
        rows: usize,
        actions: usize,
        workers: usize,
        resolve: impl Fn(usize, usize, Option<(usize, f64)>) -> Result<[f64; 3], Error> + Sync,
    ) -> Result<Vec<f64>, Error> {
        let batch =
            TraceBatch::gather::<UPLOAD, 5>(self.rewards.len(), self.lanes, workers, |row| {
                let error = Error::Transition { row };
                let r = *self.rewards.get(row).ok_or(Error::Dimensions)?;
                let d = *self.discounts.get(row).ok_or(Error::Dimensions)?;
                if !r.is_finite() || !(0.0..=1.0).contains(&d) {
                    return Err(error);
                }
                if d == 0. {
                    return Ok([r, d, 0., 0., 0.]);
                }
                let id = self
                    .successors
                    .and_then(|s| s.get(row))
                    .map_or(row, |&i| i as usize);
                if id >= rows {
                    return Err(error);
                }
                let action = match self.next_actions.get(row).copied() {
                    None | Some(-1) => None,
                    Some(a) => {
                        let b = self
                            .behavior
                            .and_then(|s| s.get(row))
                            .copied()
                            .unwrap_or(1.);
                        if a < 0 || a as usize >= actions || !(0. < b && b <= 1.) {
                            return Err(error);
                        }
                        Some((a as usize, b))
                    }
                };
                let [v, q, w] = resolve(row, id, action)?;
                Ok([r, d, v, q, w])
            })?;
        Ok(batch.data)
    }
}
