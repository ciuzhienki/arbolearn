//! Bound the return of one branch with [`BoundedMean`] or compare frozen controllers on paired episodes.
//! For several correlated reads of a single search, calibrate [`SearchCalibration`] on separate labelled roots. Use [`CandidateCalibration`] to retain a reference winner from a single forecast before search.
//!
//! [`PairedGate::select`] starts with the first controller and only adopts a later controller if its paired returns give evidence of an improvement. Use a fresh evaluation to report the selected controller's performance. See `docs/performance/validation.md` for assumptions, derivation, and a budget study.

use arbolearn::rl::{Comparison, PairError, Report, Selection};
use std::{fmt, ops::RangeInclusive};

mod evidence;
// Preserve the validation entry point for existing experiment drivers.
pub use arbolearn::learning::{FoldError, grouped_folds};
mod mean;
pub use mean::{BoundedMean, SampleError};
mod race;
mod screen;
mod search;
#[cfg(feature = "tuning")]
pub mod tuning;
pub use race::{Contest, Race, Stop};
pub use screen::{BudgetChoice, BudgetPanel, Panel, PanelError, Screen};
pub use search::{
    CandidateCalibration, CandidateGuard, SearchCalibration, SearchGuard, SearchReading,
    SearchReview,
};

/// A test fixed in advance for an improvement in mean undiscounted return.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedGate {
    low: f64,
    high: f64,
    risk: f64,
    margin: f64,
}

/// Invalid assumptions for a return bound or paired test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Bounds,
    Risk,
    Margin,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bounds => "expected finite reward bounds with positive finite width",
            Self::Risk => "expected a risk strictly between zero and one",
            Self::Margin => "expected a nonnegative margin smaller than the return range",
        })
    }
}
impl std::error::Error for ConfigError {}

/// A selection failed before a valid result could be returned. Indices start at zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error<E> {
    Empty,
    Evaluation { index: usize, error: E },
    Incompatible { index: usize, error: PairError },
    OutOfRange { index: usize, episode: usize },
}

impl<E: fmt::Debug> fmt::Display for Error<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("expected at least one controller and one trial"),
            Self::Evaluation { index, error } => write!(f, "controller {index} failed ({error:?})"),
            Self::Incompatible { index, error } => {
                write!(f, "controller {index} has incompatible trials ({error})")
            }
            Self::OutOfRange { index, episode } => write!(
                f,
                "controller {index} returned a score outside the declared range in episode {episode}"
            ),
        }
    }
}

impl<E: fmt::Debug> std::error::Error for Error<E> {}

/// Evidence for the candidate at `index` against the current choice at `incumbent`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Challenge {
    pub index: usize,
    pub incumbent: usize,
    pub comparison: Comparison,
    /// Natural log of the mixture of test supermartingales at the final episode.
    pub log_evidence: f64,
    /// Natural log of the threshold including the correction for all possible pairs.
    pub log_threshold: f64,
}

impl Challenge {
    #[must_use]
    pub fn accepted(&self) -> bool {
        self.log_evidence >= self.log_threshold
    }
}

/// A validation result with one challenge for each controller after the first.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision<T> {
    pub selection: Selection<T>,
    pub challenges: Vec<Challenge>,
}

fn check_risk(risk: f64) -> Result<(), ConfigError> {
    if risk > 0. && risk < 1. {
        Ok(())
    } else {
        Err(ConfigError::Risk)
    }
}

fn parameters(bounds: RangeInclusive<f64>, risk: f64) -> Result<(f64, f64), ConfigError> {
    let (low, high) = bounds.into_inner();
    if !(high - low).is_finite() || high <= low {
        return Err(ConfigError::Bounds);
    }
    check_risk(risk)?;
    Ok((low, high))
}

impl PairedGate {
    /// Declare a bound on the total return of **every** possible episode and a maximum probability of any false promotion in one call. See [`Self::select`] and [`Self::screen_on`] for their different comparisons. Derive the range from the task before collecting validation scores.
    ///
    /// # Errors
    ///
    /// Requires finite bounds with positive finite width and `0 < risk < 1`.
    pub fn new(bounds: RangeInclusive<f64>, risk: f64) -> Result<Self, ConfigError> {
        let (low, high) = parameters(bounds, risk)?;
        Ok(Self {
            low,
            high,
            risk,
            margin: 0.,
        })
    }

    /// Require an improvement beyond this many return units. Defaults to zero.
    ///
    /// # Errors
    ///
    /// Requires a finite nonnegative margin smaller than the width of the range.
    pub fn with_margin(mut self, margin: f64) -> Result<Self, ConfigError> {
        if !(0. ..self.high - self.low).contains(&margin) {
            return Err(ConfigError::Margin);
        }
        self.margin = margin;
        Ok(self)
    }

    fn threshold(self, count: usize) -> f64 {
        // Any earlier controller may be the incumbent after selection on the same data.
        let pairs = (count as f64 * (count - 1) as f64 * 0.5).max(1.);
        pairs.ln() - self.risk.ln()
    }

    /// Compare a fixed, ordered list of frozen controllers on identical fresh starts.
    /// Put the fallback first. The current choice is retained on insufficient evidence.
    /// Each controller is evaluated once. Only two reports need to be live at a time.
    ///
    /// Freeze the candidates, their order, and this gate independently of the validation data. Use the same task and reset distribution for every call. For each pair, successive episodes must have the same conditional mean difference given past pairs. Independent paired starts suffice. The two scores in a pair may depend on each other. Under these conditions the probability of ever adopting a controller with true gain at most the margin in this list is bounded by the supplied risk. No guarantee applies to a new adaptive list chosen on the same data.
    ///
    /// # Errors
    ///
    /// Rejects an empty list, failed evaluations, mismatched seeds, time limits, or counts, and any return outside the declared range.
    pub fn select<T, E>(
        self,
        controllers: impl IntoIterator<Item = T>,
        mut evaluate: impl FnMut(&T) -> Result<Report, E>,
    ) -> Result<Decision<T>, Error<E>> {
        let candidates: Vec<_> = controllers.into_iter().collect();
        let count = candidates.len();
        let mut iter = candidates.into_iter().enumerate();
        let (_, first) = iter.next().ok_or(Error::Empty)?;
        let mut checked = |index, controller: &T| {
            let report =
                evaluate(controller).map_err(|error| Error::Evaluation { index, error })?;
            if let Some(episode) = report
                .episodes()
                .iter()
                .position(|e| !(self.low..=self.high).contains(&e.reward))
            {
                return Err(Error::OutOfRange { index, episode });
            }
            Ok(report)
        };
        let report = checked(0, &first)?;
        let mut means = Vec::with_capacity(count);
        means.push(report.mean_reward());
        let mut selection = Selection {
            choice: first,
            index: 0,
            report,
            means,
        };
        let mut challenges = Vec::with_capacity(count - 1);
        let log_threshold = self.threshold(count);
        for (index, candidate) in iter {
            let report = checked(index, &candidate)?;
            let comparison = report
                .paired_rewards(&selection.report)
                .map_err(|error| Error::Incompatible { index, error })?;
            let log_evidence = evidence::log_mixture(
                report
                    .episodes()
                    .iter()
                    .zip(selection.report.episodes())
                    .map(|(a, b)| a.reward - b.reward),
                self.high - self.low,
                self.margin,
            );
            let challenge = Challenge {
                index,
                incumbent: selection.index,
                comparison,
                log_evidence,
                log_threshold,
            };
            selection.means.push(report.mean_reward());
            if challenge.accepted() {
                selection.index = index;
                selection.choice = candidate;
                selection.report = report;
            }
            challenges.push(challenge);
        }
        Ok(Decision {
            selection,
            challenges,
        })
    }
}
