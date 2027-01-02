//! A single sampled root whose actions are frozen controllers.
//! Every episode is a fresh terminal outcome.

use super::{PairError, Report, SelectionError};
pub use crate::sampled::HalvingBudget;
use crate::sampled::{self, Finalists, HalvingRoot};

/// A selected controller and the evidence for its selection.
#[derive(Clone, Debug, PartialEq)]
pub struct HalvingSelection<T> {
    pub choice: T,
    /// Candidate index in the original order.
    pub index: usize,
    /// The root has one action per candidate, including eliminated ones.
    /// Use [`Finalists::paired_estimates`] to reproduce the final ranking.
    pub evidence: Finalists<usize>,
}

fn check(
    report: &Report,
    seed: u64,
    count: usize,
    limit: &mut Option<usize>,
) -> Result<(), PairError> {
    if report.seed() != seed {
        return Err(PairError::Seed);
    }
    if report.episodes().len() != count {
        return Err(PairError::EpisodeCount);
    }
    if *limit.get_or_insert(report.max_steps()) != report.max_steps() {
        return Err(PairError::TimeLimit);
    }
    Ok(())
}

/// Allocate evaluation episodes by sequential halving at a sampled search root.
/// To evaluate different controllers in parallel across a whole phase,
/// use [`HalvingRoot::requests`] with the same budget.
///
/// The callback receives a frozen candidate, the evaluation seed and the
/// number of episodes. Return a [`super::evaluate`] or [`super::evaluate_batch`]
/// report using those arguments. Reset policy memory for each episode. All
/// candidates in a phase share their starts. Phase `i` uses `seed + i` with
/// wrapping addition. A phase calls the evaluator at most once per survivor.
///
/// Elimination uses the accumulated mean. The sampled search schedule
/// breaks cutoff ties with its own random stream. A partial final round
/// uses [`Finalists::paired_estimates`] before choosing the largest mean,
/// with final ties resolved by candidate order. Evaluate the winner again
/// on independent starts. A validation score used for selection can be optimistic.
///
/// # Errors
///
/// Rejects empty input, zero or unaffordable coverage, invalid survivor
/// counts and incompatible reports. At most one candidate beyond the
/// affordable initial rounds is read to detect an oversized stream.
/// A callback error carries the original candidate index. Earlier
/// calls can already have run. A partial final
/// round can push a corrected estimate outside the finite range even if
/// every observed reward is finite. This returns [`SelectionError::Schedule`]
/// with [`sampled::Error::InvalidUtility`] after evaluation.
#[allow(clippy::indexing_slicing)]
pub fn select_by_halving<T, E>(
    candidates: impl IntoIterator<Item = T>,
    seed: u64,
    budget: HalvingBudget,
    mut validate: impl FnMut(&T, u64, usize) -> Result<Report, E>,
) -> Result<HalvingSelection<T>, SelectionError<E>> {
    use SelectionError::{Empty, Evaluation, Incompatible, Schedule};
    let candidates = candidates.into_iter();
    let (lower, upper) = candidates.size_hint();
    let required = lower.max(budget.finalists as usize);
    // A zero limit rejects any nonempty iterator while preserving
    // the Empty result when the length is unknown and no row arrives.
    let capacity = if upper.is_some_and(|n| n < required) {
        0
    } else {
        budget.check_coverage(required).unwrap_or(0)
    };
    if lower > capacity {
        return Err(Schedule(sampled::Error::InvalidConfig));
    }
    let mut choices = Vec::new();
    for candidate in candidates {
        if choices.len() >= capacity {
            return Err(Schedule(sampled::Error::InvalidConfig));
        }
        choices.push(candidate);
    }
    let n = choices.len();
    if n == 0 {
        return Err(Empty);
    }
    let mut search = HalvingRoot::new((0..n).collect(), seed, budget).map_err(Schedule)?;
    let mut limit = None;
    while let Some(request) = search.next_request() {
        let index = request.slot;
        let report = validate(&choices[index], request.seed, request.episodes)
            .map_err(|error| Evaluation { index, error })?;
        check(&report, request.seed, request.episodes, &mut limit)
            .map_err(|error| Incompatible { index, error })?;
        search
            .try_submit(request, report.episodes().iter().map(|row| Ok(row.reward)))
            .map_err(Schedule)?;
    }
    let evidence = search.finish().ok_or(Schedule(sampled::Error::NoRequest))?;
    let index = evidence.best_paired_slot().map_err(Schedule)?;
    Ok(HalvingSelection {
        choice: choices.swap_remove(index),
        index,
        evidence,
    })
}

#[cfg(test)]
mod tests;
