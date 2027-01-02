//! A finite Markov decision process shared by simulation, dynamic programming, and planning.
//!
//! Each state has the same number of action slots. An empty distribution masks a slot.
//! No available slots means a terminal state. Put the terminal payoff on the incoming transition.
//!
//! ```
//! use arbolearn::rl::mdp::{Branch, Mdp};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Mdp::new(0, vec![
//!     vec![vec![Branch::new(1.0, 1, 1.0)], vec![Branch::new(1.0, 0, -0.1)]],
//!     vec![vec![], vec![]],
//! ])?;
//! let policy = model.value_iteration(0.99, 1e-9, 100)?;
//! assert_eq!(policy.actions, [Some(0), None]);
//! assert_eq!(policy.values, [1.0, 0.0]);
//! # Ok(())
//! # }
//! ```

mod _empirical;
mod _lookahead;
mod _policy;
pub use _empirical::{Empirical, FitError};
pub use _lookahead::{Iteration, Lookahead, PrioritizedIteration, TopologicalIteration};
pub use _policy::{
    BaselineModel, BaselinePolicy, DeploymentError, PolicyComparison, StateContribution,
};

#[cfg(test)]
mod _tests;

use super::{
    BatchInput, BatchPolicy, Decision, Discrete, Env, Policy, Step, control::ActionProbability,
};
use crate::rng::Rng;
#[cfg(feature = "search")]
use crate::utility::Backup;
pub use arbolearn_mdp::{Branch, Error, Mdp as Table, Row, Solution};

type View = Discrete<usize, usize>;

/// An immutable transition table and a simulation cursor. Clones share the table and can run independent episodes.
#[derive(Clone, Debug)]
pub struct Mdp {
    table: Table,
    current: Option<usize>,
}

impl From<Table> for Mdp {
    fn from(table: Table) -> Self {
        Self {
            table,
            current: None,
        }
    }
}

impl Mdp {
    /// Build the table in state, action, outcome order. Zero-probability outcomes are removed. Each nonempty row must have unit mass within `1e-10`.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes, links, discounts, probabilities, rewards, and start states.
    pub fn new(start: usize, states: Vec<Vec<Vec<Branch>>>) -> Result<Self, Error> {
        Table::new(start, states).map(Self::from)
    }

    /// Borrow the immutable solver table without copying outcomes or advancing the cursor.
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub fn start(&self) -> usize {
        self.table.start()
    }
    pub fn states(&self) -> usize {
        self.table.states()
    }
    pub fn actions(&self) -> usize {
        self.table.actions()
    }
    pub fn legal(&self, state: usize) -> Option<&[usize]> {
        self.table.legal(state)
    }

    /// A nonempty distribution for a legal state-action pair.
    pub fn outcomes(&self, state: usize, action: usize) -> Option<&[Branch]> {
        self.table.outcomes(state, action)
    }

    /// Merge outcomes with the same successor using their conditional means.
    /// See [`Table::coalesced`] for the risk-neutral assumptions and rounding limits.
    /// The result starts with a fresh simulator cursor.
    pub fn coalesced(&self) -> Self {
        self.table.coalesced().into()
    }

    /// Simulate one transition from any state without moving the live episode. Uses the same random draws and terminal convention as [`Env::step`]. A deterministic branch consumes no random words.
    ///
    /// # Errors
    ///
    /// Rejects missing states, unavailable actions, and invalid distributions.
    pub fn sample(&self, state: usize, action: usize, rng: &mut Rng) -> Result<Step<View>, Error> {
        let outcomes = self.outcomes(state, action).ok_or(Error::Action)?;
        let index = if outcomes.len() == 1 {
            0
        } else {
            crate::rng::draw_mass(outcomes.iter().map(|b| b.probability), 1., rng)
                .ok_or(Error::Distribution { state, action })?
                .0
        };
        let b = *outcomes.get(index).ok_or(Error::Shape)?;
        let next = Discrete::new(b.next, self.legal(b.next).ok_or(Error::Shape)?);
        if next.actions.is_empty() {
            Ok(Step::terminal(next, b.reward))
        } else {
            Ok(Step {
                discount: b.discount,
                ..Step::new(next, b.reward)
            })
        }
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
        self.table.action_value(state, action, gamma, values)
    }

    #[inline]
    pub(super) fn expected(
        outcomes: &[Branch],
        gamma: f64,
        value: impl Fn(usize) -> f64,
    ) -> Result<f64, Error> {
        arbolearn_mdp::kernel::expected(outcomes, gamma, value)
    }

    #[cfg(feature = "search")]
    #[inline]
    pub(super) fn expected_edges(
        edges: impl ExactSizeIterator<Item = (f64, usize, Backup<f64>)> + Clone,
        value: impl Fn(usize) -> f64,
    ) -> Result<f64, Error> {
        arbolearn_mdp::kernel::expected_edges(
            edges.map(|(p, s, edge)| {
                (
                    p,
                    s,
                    arbolearn_mdp::kernel::Edge {
                        reward: edge.reward,
                        discount: edge.discount,
                    },
                )
            }),
            value,
        )
    }
}

impl Env for Mdp {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = Error;

    fn reset(&mut self, _: &mut Rng) -> Result<View, Error> {
        self.current = Some(self.start());
        Ok(Discrete::new(
            self.start(),
            self.legal(self.start()).ok_or(Error::Shape)?,
        ))
    }

    fn step(&mut self, &action: &usize, rng: &mut Rng) -> Result<Step<View>, Error> {
        let state = self.current.ok_or(Error::NeedsReset)?;
        let row = self.sample(state, action, rng)?;
        self.current = (!row.end.done()).then_some(row.observation.state);
        Ok(row)
    }
}

fn recommendation(solution: &Solution, obs: &View) -> Result<usize, Error> {
    solution
        .actions
        .get(obs.state)
        .copied()
        .flatten()
        .filter(|a| obs.actions.contains(a))
        .ok_or(Error::Action)
}

impl Policy<View> for Solution {
    type Action = usize;
    type Info = ();
    type Error = Error;
    fn act(&mut self, obs: &View, _: &mut Rng) -> Result<Decision<usize>, Error> {
        recommendation(self, obs).map(Decision::new)
    }
}

impl BatchPolicy<View> for Solution {
    type Action = usize;
    type Info = ();
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<usize, ()>>, Error> {
        crate::rl::act_rows(self, inputs)
    }
}

impl ActionProbability<View, usize, ()> for Solution {
    fn action_probability(
        &self,
        _: &View,
        decision: &Decision<usize>,
        action: &usize,
    ) -> Option<f64> {
        Some(f64::from(decision.action == *action))
    }
}
