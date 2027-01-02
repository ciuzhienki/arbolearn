//! Collapse a finite policy tree into one value per state at each remaining depth.

use super::{Branch, Error, Mdp};

mod _baseline;
mod _common;
mod _comparison;
mod _guard;
mod _model;
mod _targets;
mod _union;
pub use _baseline::{BaselineModel, BaselinePolicy, DeploymentError};
pub use _comparison::{PolicyComparison, StateContribution};

// Check the masks and compile the nonzero actions once. End offsets separate states in the flat buffer.
type Action<'a> = (f64, &'a [Branch]);

#[derive(Clone, Copy)]
struct Decision<'a> {
    actions: &'a [Action<'a>],
    mass: f64,
}

impl Mdp {
    fn policy_action(
        &self,
        state: usize,
        choice: Option<usize>,
    ) -> Result<Option<&[Branch]>, Error> {
        self.table.policy_action(state, choice)
    }

    /// Expected return under a fixed action in each live state and `None` at each terminal. Supply the actions of a [solution](super::Solution) or save the recommendations of a planner.
    ///
    /// Each step takes one real transition, including any chance outcome. Use zero continuation after `steps`. The zero horizon evaluates to zero even for a cyclic model with `gamma = 1`.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let wait = Branch::new(0.5, 0, 0.0);
    /// let win = Branch::new(0.5, 1, 1.0);
    /// let mdp = Mdp::new(0, vec![vec![vec![wait, win]], vec![vec![]]])?;
    /// let returns = mdp.evaluate_policy(&[Some(0), None], 1.0, 3)?;
    /// assert_eq!(returns, [0.875, 0.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Checks the number of states, legal actions, the discount in `[0, 1]` and finite returns.
    pub fn evaluate_policy(
        &self,
        actions: &[Option<usize>],
        gamma: f64,
        steps: usize,
    ) -> Result<Vec<f64>, Error> {
        Plan::deterministic(self, actions)?.evaluate(gamma, steps)
    }

    /// Expected return for an independent draw from the same policy each time a state is visited. Supply one row per state in slot order, with zero probability on unavailable actions. Terminal rows are all zero. The horizon counts real transitions as in [deterministic evaluation](Self::evaluate_policy).
    ///
    /// # Errors
    ///
    /// In addition to the checks of [deterministic evaluation](Self::evaluate_policy), requires probabilities in `[0, 1]` and mass within `1e-10` of one on live rows. Accepted rows are normalized before evaluation.
    pub fn evaluate_mixture(
        &self,
        policy: &[impl AsRef<[f64]>],
        gamma: f64,
        steps: usize,
    ) -> Result<Vec<f64>, Error> {
        Plan::mixture(self, policy)?.evaluate(gamma, steps)
    }

    /// Back up one policy layer against a supplied continuation. Apply successive layers from the last decision to the first to score a time-dependent plan on a different model with the same state and action indices. For a fixed policy, [`Self::evaluate_mixture`] reuses its validated rows across all steps.
    ///
    /// This integrates the policy and the environment together. It keeps their probabilities separate until the payoff is known, even if their product would round to zero in a materialized [`Self::policy_menu`].
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 4.)], vec![Branch::new(1., 0, 1.)]],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let cash = [[1., 0.], [0.; 2]];
    /// let wait = [[0.25, 0.75], [0.; 2]];
    /// let last = task.backup_mixture(&cash, 1., &[0.; 2])?;
    /// assert_eq!(task.backup_mixture(&wait, 1., &last)?, [4.75, 0.]);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks distributions and discounts as in [`Self::evaluate_mixture`].
    /// Supply one value per state. Live continuations must be finite and terminal entries are ignored.
    pub fn backup_mixture(
        &self,
        policy: &[impl AsRef<[f64]>],
        gamma: f64,
        continuation: &[f64],
    ) -> Result<Vec<f64>, Error> {
        if !(0. ..=1.).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let plan = Plan::mixture(self, policy)?;
        let values = self.start_values(Some(continuation))?;
        let mut update = vec![0.; self.states()];
        plan.sweep(gamma, &values, &mut update)?;
        Ok(update)
    }
}

struct Plan<'a> {
    choices: Vec<Action<'a>>,
    // End offset and pre-normalization mass per state. Store the mass once even for very wide action sets.
    ends: Vec<(usize, f64)>,
    common: Vec<(usize, _common::Common)>,
}

impl<'a> Plan<'a> {
    fn deterministic(mdp: &'a Mdp, actions: &[Option<usize>]) -> Result<Self, Error> {
        if actions.len() != mdp.states() {
            return Err(Error::Shape);
        }
        let mut choices = Vec::with_capacity(mdp.states());
        let mut ends = Vec::with_capacity(mdp.states());
        for (state, &choice) in actions.iter().enumerate() {
            if let Some(outcomes) = mdp.policy_action(state, choice)? {
                choices.push((1., outcomes));
            }
            ends.push((choices.len(), 1.));
        }
        Ok(Self {
            choices,
            ends,
            common: Vec::new(),
        })
    }

    fn mixture(mdp: &'a Mdp, policy: &[impl AsRef<[f64]>]) -> Result<Self, Error> {
        if policy.len() != mdp.states() {
            return Err(Error::Shape);
        }
        let mut choices = Vec::new();
        let mut ends = Vec::with_capacity(mdp.states());
        let mut common = Vec::new();
        for (state, weights) in policy.iter().enumerate() {
            let begin = choices.len();
            let mass = mdp.visit_weights(state, weights.as_ref(), |_, p, _, outcomes| {
                choices.push((p, outcomes));
                Ok(())
            })?;
            let actions = choices.split_at_mut(begin).1;
            // A single supported action is exactly deterministic, even if its input mass differs from one by a few ulps.
            let mass = if let [(p, _)] = actions {
                *p = 1.;
                1.
            } else {
                mass
            };
            if let Some(edge) = _common::Common::compile(Decision { actions, mass }) {
                common.push((state, edge));
            }
            ends.push((choices.len(), mass));
        }
        Ok(Self {
            choices,
            ends,
            common,
        })
    }

    fn rows(&self) -> impl Iterator<Item = Decision<'_>> {
        // Each end was recorded immediately after appending this state's legal decisions.
        let mut remaining = self.choices.as_slice();
        let mut start = 0;
        self.ends.iter().map(move |&(end, mass)| {
            let (row, rest) = remaining.split_at(end - start);
            remaining = rest;
            start = end;
            Decision { actions: row, mass }
        })
    }

    // Value sweeps and their transpose must agree about which rows collapse to a single transition, including unreachable states.
    fn compiled(&self) -> impl Iterator<Item = (Decision<'_>, Option<&_common::Common>)> {
        let mut cached = self.common.iter().peekable();
        self.rows().enumerate().map(move |(state, row)| {
            let entry = cached.next_if(|(s, _)| *s == state).map(|(_, edge)| edge);
            (row, entry)
        })
    }

    fn sweep(&self, gamma: f64, values: &[f64], update: &mut [f64]) -> Result<(), Error> {
        for ((row, cached), v) in self.compiled().zip(update) {
            *v = if let Some(edge) = cached {
                edge.value(gamma, values)?
            } else {
                backup(row, gamma, values)?
            };
        }
        Ok(())
    }

    fn evaluate(&self, gamma: f64, steps: usize) -> Result<Vec<f64>, Error> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let mut values = vec![0.; self.ends.len()];
        let mut update = values.clone();
        for _ in 0..steps {
            self.sweep(gamma, &values, &mut update)?;
            if update == values {
                break;
            }
            std::mem::swap(&mut values, &mut update);
        }
        Ok(values)
    }
}

fn backup(row: Decision<'_>, gamma: f64, values: &[f64]) -> Result<f64, Error> {
    match row.actions {
        [] => Ok(0.),
        [(_, outcomes)] => Mdp::expected(outcomes, gamma, |s| {
            values.get(s).copied().unwrap_or(f64::NAN)
        }),
        _ => joint::<false>(
            row.actions.iter().copied(),
            gamma,
            values,
            1.,
            (row.mass, 1.),
        )
        .ok_or(Error::NonFinite),
    }
}

pub(super) fn joint<'a, const DIFFERENCE: bool>(
    rows: impl Iterator<Item = Action<'a>> + Clone,
    gamma: f64,
    values: &[f64],
    scale: f64,
    masses: (f64, f64),
) -> Option<f64> {
    let read = |b: &Branch| {
        let step = crate::utility::Backup {
            reward: b.reward * scale,
            discount: gamma * b.discount,
        };
        let next = values.get(b.next).copied().unwrap_or(f64::NAN);
        (b.probability, step, next * scale)
    };
    crate::root::joint_value::<_, DIFFERENCE>(
        rows.map(|(p, outcomes)| (p, outcomes.iter().map(read))),
        masses,
    )
}

#[cfg(test)]
mod _joint_tests;
