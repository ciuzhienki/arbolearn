//! Diagnose a recommendation after search without changing its allocation.

use super::{Branch, Error, Player, Utility, finite};
use std::cmp::Ordering;

/// Compare the chosen branch with independently labelled optimal actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionGrade {
    /// The chosen action is optimal.
    Hit,
    /// No visited, eligible action is optimal.
    Unseen,
    /// The best estimate of a visited optimum, ordered relative to the
    /// chosen estimate from the acting player's perspective.
    Seen(Ordering),
}

/// Compare a decision and two greedy alternatives on the same visited
/// branches. Apply labels only after choosing the action. The labels never
/// influence the search or the order in which it breaks ties.
///
/// A better estimate for an optimal move can still trail a third move.
///
/// ```
/// use arbolearn::root::{Branch, DecisionAudit, DecisionGrade};
/// use std::cmp::Ordering;
///
/// let moves = [Branch::new('a', 0.1), Branch::new('b', 0.5), Branch::new('c', 0.6)];
/// let audit = DecisionAudit::from_branches(0, &'a', moves, |a| Some(*a == 'b'))?;
/// assert_eq!(audit.grade, DecisionGrade::Seen(Ordering::Greater));
/// assert!(!audit.can_hit());
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionAudit {
    pub grade: DecisionGrade,
    /// Whether choosing the first visited maximum in input order succeeds.
    pub first_is_optimal: bool,
    maxima: usize,
    optimal_maxima: usize,
}

impl DecisionAudit {
    /// Scan the eligible branches once without allocating. Each visited slot
    /// gets one vote in a tie, regardless of its number of visits. For
    /// repeated proposals, use slot indices to identify the selected branch.
    /// Ignore zero-visit slots, including their values and labels.
    ///
    /// # Errors
    ///
    /// Rejects an unknown player, a non-finite visited payoff, a missing
    /// label (`None`), or a selection matching zero or multiple visited slots.
    pub fn from_branches<A: PartialEq, U: Utility>(
        player: Player,
        selected: &A,
        branches: impl IntoIterator<Item = Branch<A, U>>,
        mut is_optimal: impl FnMut(&A) -> Option<bool>,
    ) -> Result<Self, Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        let mut choice = None;
        let mut peak = f64::NEG_INFINITY;
        let mut best_optimal = f64::NEG_INFINITY;
        let mut first_is_optimal = false;
        let (mut maxima, mut optimal_maxima) = (0, 0);
        for branch in branches {
            if branch.visits == 0 {
                continue;
            }
            if !finite(branch.value) {
                return Err(Error::NonFinite);
            }
            let optimal = is_optimal(&branch.action).ok_or(Error::Dimensions)?;
            let q = branch.value.of(player);
            if &branch.action == selected && choice.replace((q, optimal)).is_some() {
                return Err(Error::Dimensions);
            }
            if optimal {
                best_optimal = best_optimal.max(q);
            }
            if q > peak {
                peak = q;
                first_is_optimal = optimal;
                maxima = 0;
                optimal_maxima = 0;
            }
            if q == peak {
                maxima += 1;
                optimal_maxima += usize::from(optimal);
            }
        }
        let (q, optimal) = choice.ok_or(Error::NoVisits)?;
        let grade = if optimal {
            DecisionGrade::Hit
        } else if best_optimal == f64::NEG_INFINITY {
            DecisionGrade::Unseen
        } else {
            DecisionGrade::Seen(best_optimal.partial_cmp(&q).ok_or(Error::NonFinite)?)
        };
        Ok(Self {
            grade,
            first_is_optimal,
            maxima,
            optimal_maxima,
        })
    }

    /// At least one greedy tie break would select an optimum.
    pub fn can_hit(&self) -> bool {
        self.optimal_maxima > 0
    }

    /// Every greedy tie break would select an optimum.
    pub fn must_hit(&self) -> bool {
        self.optimal_maxima == self.maxima
    }

    /// Probability of an optimal choice under uniform greedy tie breaking.
    pub fn greedy_probability(&self) -> f64 {
        self.optimal_maxima as f64 / self.maxima as f64
    }
}

#[cfg(test)]
mod tests;
