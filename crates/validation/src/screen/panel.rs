//! Compare several frozen readouts of the same expensive search.

use super::{PairedGate, Screen, evidence::Evidence};
use arbolearn::root::{self, BranchSamples};
use std::fmt;

/// Incremental counterpart of [`PairedGate::screen_on`]. Memory is
/// proportional to the number of controllers regardless of the number
/// of observations. Construct with [`PairedGate::panel`].
pub struct Panel {
    gate: PairedGate,
    scores: Vec<BranchSamples>,
    tests: Vec<Evidence>,
    rows: u64,
}

/// A rejected row leaves every paired comparison unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelError {
    Empty,
    DecreasingCost { index: usize },
    Width { expected: usize, actual: usize },
    OutOfRange { index: usize, episode: u64 },
    Capacity,
}

impl fmt::Display for PanelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("expected at least a fallback controller"),
            Self::DecreasingCost { index } => {
                write!(f, "controller {index} costs less than the preceding one")
            }
            Self::Width { expected, actual } => {
                write!(f, "expected {expected} scores, got {actual}")
            }
            Self::OutOfRange { index, episode } => write!(
                f,
                "controller {index} returned a score outside the declared range in episode {episode}"
            ),
            Self::Capacity => f.write_str("too many controllers or observations"),
        }
    }
}
impl std::error::Error for PanelError {}

impl PairedGate {
    /// Predeclare the size of a comparison against controller zero.
    /// The tests, family risk and score bounds are those of [`Self::screen_on`].
    /// Fix the candidates, fallback and sampling procedure before observing
    /// data. A row may share randomness or one tree across candidates.
    /// The conditional mean assumption must hold across successive rows.
    ///
    /// ```
    /// use arbolearn_validation::PairedGate;
    /// use arbolearn::root::Rule;
    /// let mut panel = PairedGate::new(0. ..=1., 0.05)?.panel(3)?;
    /// // Compare fixed readers on the same 32 independent positions.
    /// for _ in 0..32 {
    ///     panel.observe(&[0., 1., 0.])?;
    /// }
    /// let choice = panel.screen()?.targets_with(Rule::Argmax)?;
    /// assert_eq!(choice.policy, [(0, 0.), (1, 1.)]);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires at least one controller and space for its statistics.
    pub fn panel(self, controllers: usize) -> Result<Panel, PanelError> {
        let challengers = controllers.checked_sub(1).ok_or(PanelError::Empty)?;
        let mut scores = Vec::new();
        let mut tests = Vec::new();
        scores
            .try_reserve_exact(controllers)
            .map_err(|_| PanelError::Capacity)?;
        tests
            .try_reserve_exact(challengers)
            .map_err(|_| PanelError::Capacity)?;
        scores.resize_with(controllers, BranchSamples::new);
        tests.resize_with(challengers, || {
            Evidence::new(self.high - self.low, self.margin)
        });
        Ok(Panel {
            gate: self,
            scores,
            tests,
            rows: 0,
        })
    }
}

impl Panel {
    /// Complete paired observations so far.
    #[must_use]
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Add one score per controller in the same order every time.
    /// A row is one common trial. Keep the sample count fixed when
    /// comparing with a fixed-size experiment.
    ///
    /// # Errors
    ///
    /// Rejects incomplete or oversized rows, non-finite or out-of-range
    /// scores and counts that would exceed `u64::MAX`.
    pub fn observe(&mut self, scores: &[f64]) -> Result<(), PanelError> {
        if self.scores.len() != scores.len() {
            return Err(PanelError::Width {
                expected: self.scores.len(),
                actual: scores.len(),
            });
        }
        let (&fallback, others) = scores.split_first().ok_or(PanelError::Empty)?;
        let range = self.gate.low..=self.gate.high;
        if let Some(index) = scores.iter().position(|score| !range.contains(score)) {
            return Err(PanelError::OutOfRange {
                index,
                episode: self.rows,
            });
        }
        // Each scalar accumulator has exactly self.rows visits. Check
        // both failure conditions before changing the first one.
        let rows = self.rows.checked_add(1).ok_or(PanelError::Capacity)?;
        for (branch, &score) in self.scores.iter_mut().zip(scores) {
            branch.observe(score).map_err(|_| PanelError::Capacity)?;
        }
        for (test, &score) in self.tests.iter_mut().zip(others) {
            test.observe(score - fallback);
        }
        self.rows = rows;
        Ok(())
    }

    /// Read the same screen as a batch on this prefix. Additional trials
    /// can change eligibility. Use independent trials to measure the
    /// performance of the chosen controller.
    ///
    /// # Errors
    ///
    /// Returns [`root::Error::NoVisits`] until a complete row is available.
    pub fn screen(&self) -> Result<Screen, root::Error> {
        let mut screen = Screen::new(self.scores.len(), self.gate.risk);
        for (i, scores) in self.scores.iter().enumerate() {
            screen.branches.push(scores.branch(i)?);
        }
        screen
            .log_evidence
            .extend(self.tests.iter().map(Evidence::log));
        Ok(screen)
    }
}
