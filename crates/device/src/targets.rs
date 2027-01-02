//! Reuse the host root policy calculation on contiguous batches of action scores.

use crate::{Columns, Error, Outcome};
use arbolearn::root::{self, Branch, Rule, TrainingTargets};

mod mode;
use mode::branch_parameters;
#[cfg(any(feature = "cuda", test))]
pub(crate) use mode::parameters;
pub(crate) use mode::tree_parameters;
mod counts;
pub use counts::VisitRow;
mod joint;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
pub(crate) use joint::Weighting;
mod projection;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod short;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod softmax;
use projection::Keep;
pub use projection::RootReadout;
pub(crate) use projection::{Probabilities, Selected};
mod stream;
pub use stream::{RootBlock, RootStream};
mod support;
#[cfg(feature = "cuda")]
pub(crate) use support::Support;

/// Scalar root targets for a single objective. Slot order and padding match the input.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetColumns<Column = Vec<f64>> {
    pub actions: usize,
    /// Probability per slot in row-major order `[batch, actions]`.
    pub policy: Column,
    /// The expected score of each row under that policy.
    pub value: Column,
}

pub(crate) fn dimensions(
    actions: usize,
    scores: &[f64],
    visits: Option<&[u32]>,
    eligible: Option<&[bool]>,
) -> Result<usize, Error> {
    shape(actions, scores.len(), visits, eligible.map(<[bool]>::len))
}

pub(crate) fn shape(
    actions: usize,
    slots: usize,
    visits: Option<&[u32]>,
    flags: Option<usize>,
) -> Result<usize, Error> {
    if actions == 0
        || slots == 0
        || !slots.is_multiple_of(actions)
        || visits.is_some_and(|ns| ns.len() != slots)
        || flags.is_some_and(|count| count != slots)
    {
        return Err(Error::Dimensions);
    }
    Ok(slots / actions)
}

impl TargetColumns {
    /// Evaluate a scalar action table on the CPU. Scores may come from a one-step model, an external search, or a value network. Optional counts and eligibility flags have the same shape as the scores. With no counts every eligible action has one visit. With no mask every slot is eligible.
    ///
    /// Wide Boltzmann rows on AVX2 can differ from scalar search in the last bits of the exponential and the reduction order. Extreme inputs use [`Rule::write_targets`] directly.
    ///
    /// # Errors
    ///
    /// Requires a nonempty rectangular table. Every row must supply at least one eligible finite action. The other checks follow [`Rule::write_targets`]. All rows must use the same rule.
    pub fn from_scores(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
    ) -> Result<Self, Error> {
        Self::from_scores_parallel(actions, scores, visits, eligible, rule, 1)
    }

    /// As [`Self::from_scores`] with at most `workers` CPU threads, including the caller. Threads handle disjoint rows. Results and the first error follow input order.
    pub fn from_scores_parallel(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        workers: usize,
    ) -> Result<Self, Error> {
        RootReadout {
            actions,
            scores,
            visits,
            eligible,
            critic: None,
            rule,
            workers,
        }
        .targets()
    }

    /// Write probabilities into an existing row-major matrix and return expected Q. For a caller packing or reusing memory, this avoids a second policy allocation.
    ///
    /// # Errors
    ///
    /// Requires a buffer as long as `scores` and the same inputs as [`Self::from_scores_parallel`]. Discard the buffer on error.
    pub fn write_policy(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        workers: usize,
        policy: &mut [f64],
    ) -> Result<Vec<f64>, Error> {
        RootReadout {
            actions,
            scores,
            visits,
            eligible,
            critic: None,
            rule,
            workers,
        }
        .write_policy(policy)
    }

    /// Compute only expected scores. Reuse a row of scratch space per worker in place of the full policy matrix. The same validation and reduction order as [`Self::from_scores_parallel`] apply.
    pub fn values(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        RootReadout {
            actions,
            scores,
            visits,
            eligible,
            critic: None,
            rule,
            workers,
        }
        .values()
    }
}

impl RootReadout<'_> {
    /// Write both targets, preserving the order of root rows and action slots.
    ///
    /// # Errors
    ///
    /// As for [`TargetColumns::from_scores_parallel`]. An optional critic must also supply one finite value per eligible action.
    pub fn targets(self) -> Result<TargetColumns, Error> {
        self.rows()?;
        let mut policy = vec![0.; self.scores.len()];
        let value = self.write_policy(&mut policy)?;
        Ok(TargetColumns {
            actions: self.actions,
            policy,
            value,
        })
    }

    /// As [`Self::targets`], writing into one existing buffer of the same shape as the scores. Discard the buffer on error.
    pub fn write_policy(self, policy: &mut [f64]) -> Result<Vec<f64>, Error> {
        if policy.len() != self.scores.len() {
            return Err(Error::Dimensions);
        }
        self.calculate((policy, Keep::Dense(self.actions)))
    }

    /// Compute expected values without allocating the policy matrix. Checks all rows as in [`Self::targets`].
    pub fn values(self) -> Result<Vec<f64>, Error> {
        self.calculate((&mut [], Keep::Values))
    }

    pub(crate) fn rows(&self) -> Result<usize, Error> {
        if self.critic.is_some_and(|q| q.len() != self.scores.len()) {
            return Err(Error::Dimensions);
        }
        dimensions(self.actions, self.scores, self.visits, self.eligible)
    }

    fn calculate(self, (policy, keep): (&mut [f64], Keep<'_>)) -> Result<Vec<f64>, Error> {
        let Self {
            actions,
            scores,
            visits,
            eligible,
            critic,
            rule,
            workers,
        } = self;
        if workers == 0 {
            return Err(Error::Config);
        }
        let rows = self.rows()?;
        rule.validate(actions).map_err(|_| Error::Config)?;
        let mut value = vec![0.; rows];
        // At small sizes spawning a thread costs more than processing all rows on the caller.
        let workers = workers.min((scores.len() / 16_384).max(1));
        let workers = crate::workers::Workers::new(workers.min(rows));
        let width = rows.div_ceil(workers.limit);
        let group = |first: usize, pi: &mut [f64], values: &mut [f64]| -> Result<(), Error> {
            let start = first * actions;
            let range = start..start + values.len() * actions;
            let q = scores.get(range.clone()).ok_or(Error::Dimensions)?;
            let counts = visits.and_then(|v| v.get(range.clone()));
            let critics = critic.and_then(|v| v.get(range.clone()));
            let masks = eligible.and_then(|v| v.get(range));
            #[cfg(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            if (8..=256).contains(&actions) && !matches!(keep, Keep::Selected { .. }) {
                let rows = Self {
                    scores: q,
                    critic: critics,
                    eligible: masks,
                    visits: counts,
                    ..self
                };
                if short::try_group(rows, pi, values) {
                    return Ok(());
                }
            }
            let mut counts = counts.map(|v| v.chunks_exact(actions));
            let mut critics = critics.map(|v| v.chunks_exact(actions));
            let mut masks = masks.map(|v| v.chunks_exact(actions));
            let full = matches!(keep, Keep::Dense(_));
            let maximum = matches!(keep, Keep::Values) && rule.is_greedy();
            let one_hot = matches!(keep, Keep::Selected { .. }) && rule == Rule::Argmax;
            let mut scratch = if full || maximum || one_hot {
                Vec::new()
            } else {
                vec![0.; actions]
            };
            let mut start = keep.offset(first);
            let mut rest = pi;
            for (i, (row_q, dst)) in q.chunks_exact(actions).zip(values).enumerate() {
                let row = first + i;
                let end = keep.offset(row + 1);
                let (save, next) = rest.split_at_mut(end - start);
                rest = next;
                let output = if full {
                    &mut *save
                } else {
                    scratch.as_mut_slice()
                };
                let counts = counts.as_mut().and_then(Iterator::next);
                let mask = masks.as_mut().and_then(Iterator::next);
                let evaluator = critics.as_mut().and_then(Iterator::next);
                if maximum {
                    *dst = rule
                        .expected_masked(row_q, evaluator, counts, mask)
                        .map_err(|err| row_error(row, err))?;
                    continue;
                }
                let mut winner = None;
                *dst = if one_hot {
                    // Even unqueried rows need a validated baseline. Keep just
                    // the winning slot instead of writing a dense one-hot row.
                    let (slot, value) = root::masked_argmax(row_q, evaluator, mask)
                        .map_err(|err| row_error(row, err))?;
                    winner = Some(slot);
                    value
                } else if rule == Rule::Visits
                    && let Some(ns) = counts
                    && let Some(value) = counts::try_row(
                        row_q,
                        evaluator,
                        ns,
                        mask,
                        (!matches!(keep, Keep::Values)).then_some(&mut *output),
                    )
                {
                    value
                } else {
                    score_row(row, row_q, evaluator, counts, mask, rule, output)?
                };
                if let Keep::Selected { slots, .. } = keep {
                    let selection = slots.get(start..end).ok_or(Error::Dimensions)?;
                    for (target, &a) in save.iter_mut().zip(selection) {
                        // An unused slot can be padding. The trajectory checks each live action in time order.
                        *target = match winner {
                            Some(slot) => f64::from(a == slot),
                            None => scratch.get(a).copied().unwrap_or_default(),
                        };
                    }
                }
                start = end;
            }
            Ok(())
        };
        if workers.limit == 1 {
            group(0, policy, &mut value)?;
        } else {
            let mut jobs = Vec::with_capacity(workers.limit);
            let mut rest = policy;
            for (i, dst) in value.chunks_mut(width).enumerate() {
                let first = i * width;
                let (pi, tail) =
                    rest.split_at_mut(keep.offset(first + dst.len()) - keep.offset(first));
                rest = tail;
                jobs.push((i * width, pi, dst, Err(Error::Dimensions)));
            }
            workers.each(jobs.iter_mut(), |(first, pi, dst, result)| {
                *result = group(*first, pi, dst);
            });
            for (_, _, _, result) in jobs {
                result?;
            }
        }
        Ok(value)
    }
}

#[inline]
fn score_row(
    row: usize,
    q: &[f64],
    critic: Option<&[f64]>,
    counts: Option<&[u32]>,
    mask: Option<&[bool]>,
    rule: Rule,
    output: &mut [f64],
) -> Result<f64, Error> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if let Rule::Boltzmann(t) = rule
        && let Some(value) = softmax::try_row(q, critic, mask, t, output)
    {
        return Ok(value);
    }
    match critic {
        Some(other) => rule.write_targets_with(q, other, counts, mask, output),
        None => rule.write_targets(q, counts, mask, output),
    }
    .map_err(|err| row_error(row, err))
}

pub(crate) fn row_error(row: usize, err: root::Error) -> Error {
    match err {
        root::Error::NonFinite => Error::Numerical { row },
        root::Error::InvalidRule => Error::Config,
        root::Error::Dimensions => Error::Dimensions,
        _ => Error::Root { row },
    }
}

impl Outcome {
    /// Apply a shared root rule to **visited** slots in one player coordinate. Excluded actions and unvisited completions get no slot. To retain the search engine's full distribution read `improved` and `policy_value` directly.
    pub fn targets_with(
        &self,
        player: usize,
        rule: Rule,
    ) -> Result<TrainingTargets<usize>, root::Error> {
        if self.action.is_none() {
            return Err(root::Error::NoDecision);
        }
        if self.visits.len() != self.qvalues.len()
            || player >= self.value.len()
            || self.qvalues.iter().any(|q| q.len() != self.value.len())
        {
            return Err(root::Error::Dimensions);
        }
        rule.targets(
            0,
            self.visits
                .iter()
                .zip(&self.qvalues)
                .enumerate()
                .filter_map(|(action, (&n, q))| {
                    (n > 0).then_some(Branch {
                        action,
                        visits: u64::from(n),
                        value: *q.get(player)?,
                    })
                }),
        )
    }
}

/// A snapshot of one player's search evidence. The fields are row-major. Only visited slots participate in an explicit target rule.
#[derive(Debug, Clone, PartialEq)]
pub struct RootScores {
    pub actions: usize,
    pub scores: Vec<f64>,
    pub visits: Vec<u32>,
    pub eligible: Vec<bool>,
}

impl RootScores {
    /// Borrow this search's eligibility, scores, and counts. Supply a second critic with [`RootReadout::with_critic`] if needed.
    pub fn readout(&self, rule: Rule, workers: usize) -> RootReadout<'_> {
        RootReadout {
            actions: self.actions,
            scores: &self.scores,
            critic: None,
            visits: Some(&self.visits),
            eligible: Some(&self.eligible),
            rule,
            workers,
        }
    }
    /// Compare policy rules without running another search or selecting a player again.
    pub fn targets(&self, rule: Rule, workers: usize) -> Result<TargetColumns, Error> {
        self.readout(rule, workers).targets()
    }

    /// As [`Self::targets`] without allocating the full policy matrix.
    pub fn values(&self, rule: Rule, workers: usize) -> Result<Vec<f64>, Error> {
        self.readout(rule, workers).values()
    }
}

impl Columns {
    pub(crate) fn check_decisions(&self, player: usize) -> Result<(), Error> {
        let size = self
            .action
            .len()
            .checked_mul(self.actions)
            .ok_or(Error::Dimensions)?;
        if size == 0
            || player >= self.players
            || self.visits.len() != size
            || size.checked_mul(self.players) != Some(self.qvalues.len())
        {
            return Err(Error::Dimensions);
        }
        if let Some(row) = self
            .action
            .iter()
            .zip(self.visits.chunks_exact(self.actions))
            .position(|(&a, counts)| a < 0 || counts.iter().all(|&n| n == 0))
        {
            return Err(Error::Root { row });
        }
        Ok(())
    }

    pub(crate) fn visited(&self, player: usize) -> Result<Vec<bool>, Error> {
        self.check_decisions(player)?;
        Ok(self.visits.iter().map(|&n| n > 0).collect())
    }

    fn player_scores(&self, player: usize) -> Vec<f64> {
        self.qvalues
            .iter()
            .skip(player)
            .step_by(self.players)
            .copied()
            .collect()
    }

    /// As [`Outcome::targets_with`], preserving original columns with zero probability outside the visited support. Every row must be a decision with at least one visit.
    pub fn targets_with(&self, player: usize, rule: Rule) -> Result<TargetColumns, Error> {
        let mask = self.visited(player)?;
        let extracted;
        let scores = if self.players == 1 {
            &self.qvalues
        } else {
            extracted = self.player_scores(player);
            &extracted
        };
        TargetColumns::from_scores(self.actions, scores, Some(&self.visits), Some(&mask), rule)
    }

    /// Keep visited actions and a single player's scores for repeated target computations. Moves the visits and, for scalar searches, the score matrix out of the report without copying.
    pub fn into_root_scores(self, player: usize) -> Result<RootScores, Error> {
        let eligible = self.visited(player)?;
        let scores = if self.players == 1 {
            self.qvalues
        } else {
            self.player_scores(player)
        };
        Ok(RootScores {
            actions: self.actions,
            scores,
            visits: self.visits,
            eligible,
        })
    }
}

#[cfg(test)]
mod tests;
