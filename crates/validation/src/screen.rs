//! A fixed reference for choosing among search budgets and readouts.

use super::{Error, PairedGate, evidence};
use arbolearn::root::{self, Branch, Rule, TrainingTargets};

mod budget;
pub use budget::{BudgetChoice, BudgetPanel};
mod panel;
pub use panel::{Panel, PanelError};

/// A one-decision search over controllers. Branch zero is the fallback.
/// Later branches are available only with evidence against that same
/// fallback. Every branch has the same number of observations.
#[derive(Clone, Debug, PartialEq)]
pub struct Screen {
    branches: Vec<Branch<usize>>,
    log_evidence: Vec<f64>,
    log_threshold: f64,
}

impl Screen {
    fn new(count: usize, risk: f64) -> Self {
        let challengers = count - 1;
        Self {
            branches: Vec::with_capacity(count),
            log_evidence: Vec::with_capacity(challengers),
            log_threshold: (challengers.max(1) as f64).ln() - risk.ln(),
        }
    }

    /// Mean validation scores and counts in the supplied order, including
    /// rejected candidates. Keep independent rows for reporting performance.
    #[must_use]
    pub fn branches(&self) -> &[Branch<usize>] {
        &self.branches
    }

    /// Log evidence for an improvement over branch zero. The reference
    /// and unknown controller indices have no test.
    #[must_use]
    pub fn log_evidence(&self, index: usize) -> Option<f64> {
        self.log_evidence.get(index.checked_sub(1)?).copied()
    }

    /// Minimum log evidence required to admit any new controller.
    #[must_use]
    pub fn log_threshold(&self) -> f64 {
        self.log_threshold
    }

    /// Surviving branches keep the original candidate indices.
    pub fn eligible(&self) -> impl Iterator<Item = Branch<usize>> + '_ {
        self.branches
            .iter()
            .copied()
            .filter(|b| self.admitted(b.action))
    }

    fn admitted(&self, index: usize) -> bool {
        index == 0
            || self
                .log_evidence(index)
                .is_some_and(|v| v >= self.log_threshold)
    }

    /// First eligible maximum at each successive cost ceiling. Supply
    /// controllers from cheapest to most expensive and take the last
    /// index within each group of equal cost.
    pub fn incumbents(&self) -> impl Iterator<Item = usize> + '_ {
        self.branches
            .iter()
            .scan((0, f64::NEG_INFINITY), |(winner, best), b| {
                if self.admitted(b.action) && b.value > *best {
                    *winner = b.action;
                    *best = b.value;
                }
                Some(*winner)
            })
    }

    /// Read out a policy over the surviving controller indices. A sampled
    /// action chooses one controller for a complete episode.
    ///
    /// # Errors
    ///
    /// As for [`Rule::targets`], on the surviving set.
    pub fn targets_with(&self, rule: Rule) -> Result<TrainingTargets<usize>, root::Error> {
        rule.targets(0, self.eligible())
    }
}

impl PairedGate {
    /// Compare each controller to the first one on all the supplied rows.
    /// Choose by validation value among the eligible branches. A small
    /// improvement over another admitted controller needs no separate test.
    ///
    /// Predeclare the controllers, score range and row order as for
    /// [`Self::select`]. With `k` challengers the threshold is `k / risk`
    /// in evidence units. A union bound controls the probability of admitting
    /// any challenger whose true gain over the fallback is at most the
    /// margin. This comparison gives no ordering guarantee among challengers.
    /// Use [`Self::race_on`] to test upgrades against the current choice.
    /// When several controllers reuse one search on each row, use
    /// [`Self::panel`] to stream their scores together.
    ///
    /// # Errors
    ///
    /// Rejects an empty list, empty rows, any evaluation failure, or a
    /// score outside the declared range.
    pub fn screen_on<T, O, E>(
        self,
        controllers: &[T],
        rows: &[O],
        mut evaluate: impl FnMut(&T, &O) -> Result<f64, E>,
    ) -> Result<Screen, Error<E>> {
        if controllers.is_empty() || rows.is_empty() {
            return Err(Error::Empty);
        }
        let mut screen = Screen::new(controllers.len(), self.risk);
        let mut fallback = Vec::new();
        let mut scores = Vec::with_capacity(rows.len());
        for (index, candidate) in controllers.iter().enumerate() {
            scores.clear();
            for (episode, row) in rows.iter().enumerate() {
                let score =
                    evaluate(candidate, row).map_err(|error| Error::Evaluation { index, error })?;
                if !(self.low..=self.high).contains(&score) {
                    return Err(Error::OutOfRange { index, episode });
                }
                scores.push(score);
            }
            // The range check above rules out every non-finite sample.
            let branch = Branch::from_returns(index, &scores).map_err(|_| Error::Empty)?;
            screen.branches.push(branch);
            if index == 0 {
                fallback = std::mem::replace(&mut scores, Vec::with_capacity(rows.len()));
            } else {
                screen.log_evidence.push(evidence::log_mixture(
                    scores.iter().zip(&fallback).map(|(x, y)| x - y),
                    self.high - self.low,
                    self.margin,
                ));
            }
        }
        Ok(screen)
    }
}
