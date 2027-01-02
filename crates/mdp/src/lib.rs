//! Value iteration on a finite Markov decision process.
//!
//! Build states in index order. Give every state the same action width.
//! Each action lists its chance outcomes. An empty list disables that action, and a state with no legal action is terminal.
//!
//! ```
//! use arbolearn_mdp::{Branch, Mdp};
//!
//! let model = Mdp::new(0, vec![
//!     vec![vec![Branch::new(1., 0, 1.)], vec![Branch::new(1., 1, 3.)]],
//!     vec![vec![], vec![]],
//! ])?;
//! let result = model.value_iteration(0.5, 1e-12, 100)?;
//! assert_eq!(result.actions, [Some(1), None]);
//! assert_eq!(result.values, [3., 0.]);
//! assert_eq!(result.residual, 0.);
//! # Ok::<(), arbolearn_mdp::Error>(())
//! ```
//!
//! The solver has no simulator, random stream, or learning dependency.
//! Cloning a table shares the immutable transition storage.

mod coalesce;
#[doc(hidden)]
pub mod kernel;
mod solve;

use arbolearn_numerics::binary::{Products, dot};
use std::sync::Arc;

/// One outcome. The successor is a state index, including for terminal states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch {
    pub probability: f64,
    pub next: usize,
    pub reward: f64,
    /// Task discount, multiplied by the agent's discount. Ignored at terminals.
    pub discount: f64,
}

impl Branch {
    pub fn new(probability: f64, next: usize, reward: f64) -> Self {
        Self {
            probability,
            next,
            reward,
            discount: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Start,
    Distribution { state: usize, action: usize },
    NeedsReset,
    Action,
    Policy { state: usize },
    Iteration,
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Shape => "expected nonempty state and action dimensions of consistent width",
            Self::Start => "invalid initial state or start distribution",
            Self::Distribution { state, action } => {
                return write!(f, "invalid distribution at state {state}, action {action}");
            }
            Self::NeedsReset => "reset the environment before the next action",
            Self::Action => "unavailable action",
            Self::Policy { state } => return write!(f, "invalid policy at state {state}"),
            Self::Iteration => "invalid discount, tolerance or iteration count",
            Self::NonFinite => "nonfinite Bellman update",
        })
    }
}

impl std::error::Error for Error {}
/// A validated transition row. Restricted tables can share the same outcomes.
#[derive(Debug)]
pub struct Row {
    legal: Vec<usize>,
    actions: Arc<[Vec<Branch>]>,
}

impl Row {
    /// Strictly increasing indices of the playable actions.
    pub fn legal(&self) -> &[usize] {
        &self.legal
    }

    /// Look up a playable action, respecting any restriction.
    pub fn outcomes(&self, action: usize) -> Option<&[Branch]> {
        let dist = self.actions.get(action)?;
        // A restricted model shares outcomes with its source. Only the retained slots are playable.
        if dist.is_empty()
            || (self.legal.len() != self.actions.len()
                && self.legal.binary_search(&action).is_err())
        {
            return None;
        }
        Some(dist)
    }
}

// Nonnegative weights bound every rounded prefix by the final mass.
// Allow one epsilon per addition and one for subtraction. The extra factor of two covers rounding when computing the bound itself.
fn transition_mass(mass: f64, outcomes: &[Branch]) -> Option<f64> {
    const TOLERANCE: f64 = 1e-10;
    let distance = (mass - 1.).abs();
    let error = (outcomes.len() as f64 + 1.) * (2. * f64::EPSILON) * mass.max(1.);
    if (distance - TOLERANCE).abs() > error {
        return (distance <= TOLERANCE).then_some(mass);
    }
    recover_mass(outcomes, TOLERANCE)
}

// Compare the exact difference to the tolerance before rounding the denominator. Rounding the total first would reject [1, tolerance].
#[cold]
fn recover_mass(outcomes: &[Branch], tolerance: f64) -> Option<f64> {
    let mut difference = Products::zero();
    for b in outcomes {
        difference.add(b.probability, 1.);
    }
    difference.add(-1., 1.);
    let side = difference.sign();
    if side.is_eq() {
        return Some(1.);
    }
    difference.add(if side.is_lt() { tolerance } else { -tolerance }, 1.);
    (difference.sign() != side).then(|| dot(outcomes.iter().map(|b| (b.probability, 1.))))
}

/// A finite, immutable transition table. Terminal states have a value of zero.
#[derive(Clone, Debug)]
pub struct Mdp {
    rows: Arc<[Row]>,
    width: usize,
    start: usize,
}

impl Mdp {
    /// Build the table in state, action, outcome order. Zero-probability outcomes are removed. Each nonempty row must have unit mass within `1e-10`.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes, links, discounts, probabilities, rewards, and start states.
    pub fn new(start: usize, states: Vec<Vec<Vec<Branch>>>) -> Result<Self, Error> {
        Self::from_rows(start, states, true)
    }

    /// Keep probabilities obtained by dividing positive counts by their exact sum.
    /// Unlike [`Self::new`], this preserves the supplied bits of nontrivial laws, independent of successor order. A single positive outcome always gets probability one.
    ///
    /// # Errors
    ///
    /// The ordinary shape and edge checks apply. The exact sum of each nonempty law must be within `2^-53` of one. This covers correctly rounded normal ratios whose unrounded values sum to one.
    pub fn from_normalized(start: usize, states: Vec<Vec<Vec<Branch>>>) -> Result<Self, Error> {
        Self::from_rows(start, states, false)
    }

    fn from_rows(
        start: usize,
        states: Vec<Vec<Vec<Branch>>>,
        normalize: bool,
    ) -> Result<Self, Error> {
        let width = states.first().ok_or(Error::Shape)?.len();
        let count = states.len();
        if width == 0 {
            return Err(Error::Shape);
        }
        let mut rows = Vec::with_capacity(count);
        for (state, mut actions) in states.into_iter().enumerate() {
            if actions.len() != width {
                return Err(Error::Shape);
            }
            let mut legal = Vec::new();
            for (action, outcomes) in actions.iter_mut().enumerate() {
                if outcomes.is_empty() {
                    continue;
                }
                let invalid = Error::Distribution { state, action };
                let mut mass = 0.0;
                for b in outcomes.iter() {
                    if !b.reward.is_finite() || !(0.0..=1.0).contains(&b.discount) {
                        return Err(invalid);
                    }
                    if b.next >= count || !(0.0..=1.0).contains(&b.probability) {
                        return Err(invalid);
                    }
                    mass += b.probability;
                }
                if normalize {
                    mass = transition_mass(mass, outcomes).ok_or(invalid)?;
                } else if outcomes.len() > 2 || mass != 1. {
                    // Each ratio loses at most half an epsilon relative to its exact value. With at most two terms, a rounded sum of one already proves this bound.
                    recover_mass(outcomes, f64::EPSILON / 2.).ok_or(invalid)?;
                }
                outcomes.retain(|b| b.probability > 0.0);
                if (normalize || outcomes.len() == 1) && mass != 1. {
                    for b in outcomes {
                        b.probability /= mass;
                    }
                }
                legal.push(action);
            }
            rows.push(Row {
                legal,
                actions: actions.into(),
            });
        }
        if rows.get(start).is_none_or(|row| row.legal.is_empty()) {
            return Err(Error::Start);
        }
        Ok(Self {
            rows: rows.into(),
            width,
            start,
        })
    }

    pub fn start(&self) -> usize {
        self.start
    }
    pub fn states(&self) -> usize {
        self.rows.len()
    }
    pub fn actions(&self) -> usize {
        self.width
    }
    pub fn legal(&self, state: usize) -> Option<&[usize]> {
        Some(&self.rows.get(state)?.legal)
    }
    /// A nonempty distribution for a legal state-action pair.
    pub fn outcomes(&self, state: usize, action: usize) -> Option<&[Branch]> {
        self.rows.get(state)?.outcomes(action)
    }

    /// Borrow all states in their original order.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Validate one policy recommendation. Only a terminal state may omit its action.
    pub fn policy_action(
        &self,
        state: usize,
        choice: Option<usize>,
    ) -> Result<Option<&[Branch]>, Error> {
        match choice {
            Some(a) => self
                .outcomes(state, a)
                .map(Some)
                .ok_or(Error::Policy { state }),
            None if self.legal(state).is_some_and(<[usize]>::is_empty) => Ok(None),
            None => Err(Error::Policy { state }),
        }
    }

    /// Keep the union of one or more complete policies, preserving action indices.
    /// Every policy must choose a legal action at each live state, even if unreachable.
    pub fn policy_union(&self, policies: &[impl AsRef<[Option<usize>]>]) -> Result<Self, Error> {
        if policies.is_empty() || policies.iter().any(|p| p.as_ref().len() != self.states()) {
            return Err(Error::Shape);
        }
        self.restrict(|state, allowed| {
            for policy in policies {
                let action = *policy.as_ref().get(state).ok_or(Error::Shape)?;
                self.policy_action(state, action)?;
                if let Some(a) = action {
                    allowed.push(a);
                }
            }
            Ok(())
        })
    }

    /// Retain a nonempty subset of the legal actions at each live state.
    /// Append proposals to the empty buffer provided for each state. The table sorts and deduplicates them, then shares the original outcome storage.
    /// Terminals must stay empty.
    pub fn restrict(
        &self,
        mut propose: impl FnMut(usize, &mut Vec<usize>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut rows = Vec::with_capacity(self.states());
        let mut proposals = Vec::new();
        for (state, source) in self.rows.iter().enumerate() {
            proposals.clear();
            propose(state, &mut proposals)?;
            proposals.sort_unstable();
            proposals.dedup();
            if source.legal.is_empty() != proposals.is_empty()
                || proposals.iter().any(|&a| source.outcomes(a).is_none())
            {
                return Err(Error::Action);
            }
            rows.push(Row {
                legal: proposals.clone(),
                actions: Arc::clone(&source.actions),
            });
        }
        Ok(Self {
            rows: rows.into(),
            width: self.width,
            start: self.start,
        })
    }

    /// Expected one-step return through a legal action with a frozen value per state.
    ///
    /// This is the action value in one sweep of [`Self::value_iteration`]. It is also the value of the first visit to the corresponding edge of a fresh finite search model. A random transition uses its complete distribution, with no sampling or tree allocation. Terminal values are ignored.
    ///
    /// # Errors
    ///
    /// Rejects malformed dimensions, invalid discounts, unavailable actions, and non-finite returns. Only values needed by this action are read.
    pub fn action_value(
        &self,
        state: usize,
        action: usize,
        gamma: f64,
        values: &[f64],
    ) -> Result<f64, Error> {
        if values.len() != self.states() {
            return Err(Error::Shape);
        }
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let outcomes = self.outcomes(state, action).ok_or(Error::Action)?;
        kernel::expected(outcomes, gamma, |s| {
            if self.legal(s).is_some_and(|a| !a.is_empty()) {
                values.get(s).copied().unwrap_or_default()
            } else {
                0.0
            }
        })
    }

    // The continuation has already been zeroed at terminals.
    #[inline]
    fn score(outcomes: &[Branch], gamma: f64, values: &[f64]) -> Result<f64, Error> {
        kernel::expected(outcomes, gamma, |s| {
            values.get(s).copied().unwrap_or(f64::NAN)
        })
    }
}

/// The greedy policy and the values used to choose its actions.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub values: Vec<f64>,
    pub actions: Vec<Option<usize>>,
    pub sweeps: usize,
    /// Maximum absolute difference between the returned values and one more Bellman update.
    pub residual: f64,
}

#[test]
fn transition_mass_includes_both_exact_boundaries_in_either_order() {
    let tolerance = 1e-10_f64;
    let e = 0.5 * f64::EPSILON;
    let low = 1. - tolerance;
    let tail = (1. - low) - tolerance;
    for (mut p, accepted) in [
        ([1., tolerance, 0., 0.], true),
        ([1., tolerance, f64::from_bits(1), 0.], false),
        ([1., e, e, tolerance - e], false),
        ([low, tail, 0., 0.], true),
        ([low, tail.next_down(), 0., 0.], false),
    ] {
        for _ in 0..2 {
            let edges = p.map(|x| Branch::new(x, 0, 0.)).to_vec();
            let result = Mdp::new(0, vec![vec![edges]]);
            let expected = (!accepted).then_some(Error::Distribution {
                state: 0,
                action: 0,
            });
            assert_eq!(result.err(), expected, "{p:?}");
            p.reverse();
        }
    }
}
