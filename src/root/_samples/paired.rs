//! Paired returns of two alternatives on shared scenarios.

use super::{BranchSamples, Error};
use crate::root::mean_step;

/// Equally weighted changes from the baseline. Counts use exact comparisons.
/// A lower score can be preferable for a cost or a loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comparison {
    /// Mean of individual differences, candidate minus baseline.
    pub mean_delta: f64,
    /// Sample standard deviation of the differences divided by the square root of the number of pairs. Absent with only one pair.
    pub standard_error: Option<f64>,
    pub higher: usize,
    pub equal: usize,
    pub lower: usize,
}

/// Compare frozen decisions or predictions on matching observations.
/// The difference is formed before averaging. A shared difficulty effect cancels even if the individual scores vary widely.
///
/// For a standard error across independent groups, supply one pair of group means per group. Repeated decisions on one trajectory or fits on the same training data need not be independent. Reserve fresh data for evaluation after choosing a winner.
///
/// ```
/// use arbolearn::root::PairedSamples;
/// let mut pairs = PairedSamples::new();
/// for (candidate, baseline) in [(101., 100.), (3., 2.), (-9., -10.)] {
///     pairs.observe(candidate, baseline)?;
/// }
/// let summary = pairs.comparison()?;
/// assert_eq!(summary.higher, 3);
/// assert_eq!(summary.mean_delta, 1.);
/// assert_eq!(summary.standard_error, Some(0.));
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Default)]
pub struct PairedSamples {
    differences: BranchSamples,
    center: f64,
    error: f64,
    higher: usize,
    lower: usize,
}

impl PairedSamples {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add the two scores for one shared scenario.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite difference or more than `usize::MAX` pairs.
    /// The previous comparison stays intact on failure.
    pub fn observe(&mut self, candidate: f64, baseline: f64) -> Result<(), Error> {
        if self.differences.visits() == usize::MAX as u64 {
            return Err(Error::Dimensions);
        }
        let x = candidate - baseline;
        self.differences.observe(x)?;
        self.higher += usize::from(x > 0.);
        self.lower += usize::from(x < 0.);
        let count = self.differences.visits();
        if count == 1 {
            self.center = x;
        } else {
            // Use the running center only for the variance recurrence.
            // Update the square root of M2 / (n * (n - 1)) directly.
            let (center, step) = mean_step(self.center, x, count);
            self.center = center;
            let n = count as f64;
            self.error = (self.error * ((n - 2.) / n).sqrt()).hypot(step);
        }
        Ok(())
    }

    /// Snapshot the comparison, rounding the mean as one branch of differences.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] before the first pair.
    pub fn comparison(&self) -> Result<Comparison, Error> {
        let branch = self.differences.branch(())?;
        Ok(Comparison {
            mean_delta: branch.value,
            standard_error: (branch.visits > 1).then_some(self.error),
            higher: self.higher,
            lower: self.lower,
            equal: branch.visits as usize - self.higher - self.lower,
        })
    }
}

#[test]
fn pair_errors_leave_previous_observations_intact() {
    let mut pairs = PairedSamples::new();
    assert_eq!(pairs.comparison(), Err(Error::NoVisits));
    pairs.observe(5., 2.).unwrap();
    let single = pairs.comparison().unwrap();
    assert_eq!((single.mean_delta, single.standard_error), (3., None));
    for invalid in [f64::NAN, f64::MAX, f64::INFINITY] {
        assert_eq!(pairs.observe(invalid, -f64::MAX), Err(Error::NonFinite));
        assert_eq!(pairs.comparison(), Ok(single));
    }
    pairs.observe(1., 1.).unwrap();
    pairs.observe(5., 8.).unwrap();
    let summary = pairs.comparison().unwrap();
    assert_eq!((summary.higher, summary.equal, summary.lower), (1, 1, 1));
    assert_eq!(summary.mean_delta, 0.);
    assert!((summary.standard_error.unwrap() - 3f64.sqrt()).abs() < 1e-14);
}
