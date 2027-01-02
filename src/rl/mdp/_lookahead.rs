//! Solve a fully expanded policy tree by sharing the continuation at each state and remaining depth.

use super::{Error, Mdp, Solution, View};
use crate::rl::control::{DecisionRule, Scorer, Scores, ValuePolicy};
use crate::root::{BranchRule, Rule};

mod _components;
mod _plan;
mod _priority;
pub use _components::TopologicalIteration;
pub use _priority::PrioritizedIteration;
#[cfg(test)]
mod _tests;

/// Repeated sweeps of a full policy tree, starting from zero continuation. The policy takes one more decision using the returned continuation values.
#[derive(Clone, Debug)]
pub struct Iteration<R = Rule> {
    pub policy: ValuePolicy<Lookahead, R>,
    /// Number of sweeps accepted, excluding the final residual check.
    pub sweeps: usize,
    /// Maximum absolute change one additional sweep would make to the returned continuation.
    pub residual: f64,
}

/// Scores for a given number of remaining environment steps. Obtain a policy from [`Mdp::lookahead`] or [`Mdp::countdown`]. The immutable transition table is shared with the simulator. A real step never changes these predictions.
#[derive(Clone, Debug)]
pub struct Lookahead {
    model: Mdp,
    gamma: f64,
    values: Vec<f64>,
}

impl Lookahead {
    /// Values **after** one more environment step. The same vector can initialize a finite search model to compare first visits.
    pub fn continuation(&self) -> &[f64] {
        &self.values
    }

    /// Draw the same successor as [`Mdp::sample`] and center its reward for risk-neutral planning. With this layer's learner discount, the first backup of [`Self::continuation`] recovers the exact expected action value up to rounding. Further visits add the discounted change in the sampled successor's estimate.
    ///
    /// This integrates one action's outcome distribution on demand. It changes the distribution of returns. Keep the original transitions for replay, risk-sensitive objectives, distributional estimates, and evaluation of the actual task score.
    ///
    /// # Errors
    ///
    /// Invalid pairs or non-finite action values or corrected rewards leave the random stream unchanged.
    pub fn sample_centered(
        &self,
        state: usize,
        action: usize,
        rng: &mut crate::rng::Rng,
    ) -> Result<crate::rl::Step<View>, Error> {
        let target = self
            .model
            .action_value(state, action, self.gamma, &self.values)?;
        if self
            .model
            .outcomes(state, action)
            .is_some_and(|row| row.len() == 1)
        {
            // A deterministic model needs no correction. Keep small rewards even when adding a large estimate rounds them away.
            return self.model.sample(state, action, rng);
        }
        let mut draws = rng.clone();
        let mut step = self.model.sample(state, action, &mut draws)?;
        let estimate = *self
            .values
            .get(step.observation.state)
            .ok_or(Error::Shape)?;
        let discount = step.backup(self.gamma).discount;
        step.reward = crate::utility::Backup::from_target(target, estimate, discount).reward;
        if !step.reward.is_finite() {
            return Err(Error::NonFinite);
        }
        *rng = draws;
        Ok(step)
    }

    /// Back up every legal action at a live state. Integrate each chance outcome exactly.
    pub fn at(&self, state: usize) -> Result<Scores<usize>, Error> {
        self.row(state, None)
    }

    fn row(&self, state: usize, observation: Option<&View>) -> Result<Scores<usize>, Error> {
        let row = self.model.table.rows().get(state).ok_or(Error::Action)?;
        // A complete observation has the table's validated action order.
        // Share the sweep path, including its rejection of empty decisions.
        let requested = match observation {
            Some(obs) if obs.actions != row.legal() => {
                obs.check_actions().map_err(|_| Error::Action)?;
                Some(obs.actions.as_slice())
            }
            _ => None,
        };
        let branches = arbolearn_mdp::kernel::expand(row, requested, self.gamma, &self.values);
        if branches.len() == 0 {
            return Err(Error::Action);
        }
        let mut values = Vec::with_capacity(branches.len());
        for branch in branches {
            values.push(branch?);
        }
        Ok(Scores { player: 0, values })
    }
}

impl Scorer<View> for Lookahead {
    type Action = usize;
    type Utility = f64;
    type Error = Error;

    /// Observations can mask additional actions at the root or list them in a different order.
    fn scores(&mut self, observations: &[&View]) -> Result<Vec<Scores<usize>>, Error> {
        observations
            .iter()
            .map(|obs| self.row(obs.state, Some(obs)))
            .collect()
    }
}

impl Mdp {
    /// Plan over a fixed number of real transitions. Each new decision starts with the original horizon. Use [`Self::countdown`] for a time limit.
    ///
    /// Begin with `leaf`, or zero if omitted. At every decision score each legal action once and apply `rule` to those expectations. Thus [`Rule::Visits`] is uniform and [`Rule::GREEDY`] gives a finite-horizon maximum with uniform ties. A [`crate::root::PriorUpdate`] uses equal prior weights. For state-dependent priors use [`crate::rl::control::ActionPrior`]. A stochastic transition consumes a single step. Storage beyond the model is linear in the number of states and action slots per row, plus one weight per legal action for a prior update.
    ///
    /// The returned policy has a fixed continuation. Changing its rule changes just the root. Rebuild the plan to change the rule at every depth.
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, mdp::{Mdp, Branch}};
    /// use arbolearn::root::Rule;
    /// let model = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(0.5,0,0.), Branch::new(0.5,1,1.)], vec![Branch::new(1.,1,0.6)]],
    ///     vec![vec![],vec![]],
    /// ])?;
    /// let mut policy = model.lookahead(1., 2, Rule::GREEDY, None)?;
    /// let root = Discrete::new(0, [1,0]);
    /// let out = policy.targets(&[&root])?;
    /// assert_eq!(out[0].policy, [(1,0.),(0,1.)]);
    /// assert_eq!(out[0].value, Some(0.8));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires a positive horizon, a discount in `[0, 1]`, a rule valid on every live state, and finite estimates on live states. A supplied leaf vector must have one entry per state. Ignore terminal estimates. Reject non-finite intermediate returns.
    pub fn lookahead<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        steps: usize,
        rule: R,
        leaf: Option<&[f64]>,
    ) -> Result<ValuePolicy<Lookahead, R>, Error> {
        self.expand(gamma, steps, rule, leaf, None)
    }

    /// Prepare policies with one through `steps` transitions left, sharing all intermediate backups. Pop the last policy at each real step to shorten the horizon as time runs out. Stores up to `steps * states` continuation values. The checks are the same as for [`Self::lookahead`].
    pub fn countdown<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        steps: usize,
        rule: R,
        leaf: Option<&[f64]>,
    ) -> Result<Vec<ValuePolicy<Lookahead, R>>, Error> {
        let mut layers = Vec::new();
        layers.try_reserve_exact(steps).map_err(|_| Error::Shape)?;
        let last = self.expand(gamma, steps, rule, leaf, Some(&mut layers))?;
        layers.push(last);
        Ok(layers)
    }

    fn expand<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        steps: usize,
        rule: R,
        leaf: Option<&[f64]>,
        layers: Option<&mut Vec<ValuePolicy<Lookahead, R>>>,
    ) -> Result<ValuePolicy<Lookahead, R>, Error> {
        if steps == 0 || !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let mut values = self.start_values(leaf)?;
        let mut sweep = Sweep::new(self, rule)?;
        if steps == 1 {
            return Ok(self.policy(gamma, sweep.readout, values));
        }
        let mut next = vec![0.; self.states()];
        sweep.advance(steps - 1, gamma, &mut values, &mut next, layers)?;
        Ok(self.policy(gamma, sweep.readout, values))
    }

    pub(super) fn start_values(&self, leaf: Option<&[f64]>) -> Result<Vec<f64>, Error> {
        if leaf.is_some_and(|v| v.len() != self.states()) {
            return Err(Error::Shape);
        }
        let mut values = leaf.map_or_else(|| vec![0.; self.states()], <[f64]>::to_vec);
        for (row, x) in self.table.rows().iter().zip(&mut values) {
            if row.legal().is_empty() {
                *x = 0.;
                continue;
            }
            if !x.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        Ok(values)
    }

    fn policy<R>(&self, gamma: f64, rule: R, values: Vec<f64>) -> ValuePolicy<Lookahead, R> {
        ValuePolicy::new(
            Lookahead {
                model: self.clone(),
                gamma,
                values,
            },
            rule,
        )
    }

    /// Repeatedly apply the same one-visit root rule at every live state. Each sweep adds one decision layer, including the complete chance distribution after each action. Starting from zero, stop when another sweep would change no state by more than `tolerance` or after `limit` sweeps.
    ///
    /// The result acts like [`Self::lookahead`] with `sweeps + 1` steps. Check [`Iteration::residual`] before treating it as stationary. In particular the expected score under a Boltzmann policy is not the log-sum-exp backup, and the iteration can fail to converge even with discounting.
    ///
    /// For a discounted scalar model, a fixed state prior and
    /// [`crate::root::PriorValue::Soft`] give a contraction, also with a fixed KL cap. The backup maximizes a family of expectations minus penalties independent of Q. A change of at most `d` in every score therefore changes its value by at most `d`. With `gamma < 1`, the distance of the returned continuation to the fixed point is at most `residual / (1 - gamma)` in exact arithmetic.
    ///
    /// Each sweep chooses a policy from the per-action scores, then evaluates mixed actions jointly with their chance outcomes before charging any regularization cost. A standalone score table retains only the rounded action values.
    ///
    /// `Rule::Visits` visits each action once and thus evaluates uniform play. For a greedy policy with deterministic tie breaking use [`Self::value_iteration`].
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Mdp, Branch};
    /// use arbolearn::root::Rule;
    /// let model = Mdp::new(0, vec![vec![
    ///     vec![Branch::new(1., 0, 1.)],
    ///     vec![Branch::new(1., 0, 3.)],
    /// ]])?;
    /// let result = model.iterate(0.5, 1e-10, 100, Rule::Visits)?;
    /// assert!(result.residual <= 1e-10);
    /// assert!((result.policy.source.continuation()[0] - 4.).abs() < 3e-10);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks the discount in `[0, 1]`, a finite nonnegative tolerance, a positive limit, a valid rule at each decision and finite action values.
    pub fn iterate<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
        rule: R,
    ) -> Result<Iteration<R>, Error> {
        let mut sweep = Sweep::new(self, rule)?;
        let (values, sweeps, residual) = arbolearn_mdp::kernel::synchronous(
            &self.table,
            gamma,
            tolerance,
            limit,
            |_, values, next| sweep.apply(values, gamma, next),
        )?;
        Ok(Iteration {
            policy: self.policy(gamma, sweep.readout, values),
            sweeps,
            residual,
        })
    }

    /// Synchronous maximizing updates from zero. Ties use the lower index. Check [`Solution::residual`] for convergence, particularly at a discount of one.
    ///
    /// After ten ordinary sweeps this can prove that a winner remains strictly best at every later check. Recompute its score and skip its challengers. The final residual check and all updates match [`Self::dense_value_iteration`].
    ///
    /// Try this only with a discount strictly between zero and one, at least four action slots, more stochastic actions than states, room for another update, and a last residual times the discount above tolerance. A failed proof or low coverage leaves full scans available.
    ///
    /// Optional storage costs three indices and three `f64` values per state, at most one eighth of the transition table payload. If it cannot be reserved the solve continues with full scans. Use [`Self::dense_value_iteration`] to avoid this allocation or
    /// [`Self::screened_value_iteration`] for a bound that can also apply at unit discount.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::iterate`] with [`Rule::GREEDY`].
    pub fn value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.table.value_iteration(gamma, tolerance, limit)
    }

    /// Compute [`Self::value_iteration`] with a full scan of every legal action on every check.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::value_iteration`].
    pub fn dense_value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.table.dense_value_iteration(gamma, tolerance, limit)
    }

    /// Compute the same solution as [`Self::value_iteration`], skipping actions whose scores provably cannot win this check.
    ///
    /// Useful for many updates with wide action sets and persistent gaps. Each check recomputes the leaders. Close contests can require a full scan. The first nine checks always use full scans, and narrow models stay on that path.
    ///
    /// Screening requests four extra indices and two `f64` values per state. If reservation fails, the solver continues with full scans. Use [`Self::dense_value_iteration`] to avoid this allocation.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::value_iteration`], including non-finite scores of losing actions.
    pub fn screened_value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.table.screened_value_iteration(gamma, tolerance, limit)
    }
}

// Keep the maximizing path streaming. Other rules reuse a single row of storage at every depth.
struct Sweep<'a, R> {
    model: &'a Mdp,
    readout: R,
    rule: BranchRule,
    priors: Vec<f64>,
    offsets: Vec<usize>,
    scores: Vec<f64>,
    weights: Vec<f64>,
}

impl<'a, R: DecisionRule<View, usize> + Clone> Sweep<'a, R> {
    fn new(model: &'a Mdp, readout: R) -> Result<Self, Error> {
        let rule = readout.branch_rule();
        let mut priors = Vec::new();
        let mut offsets = Vec::new();
        // One compact pass in state and legal-action order. A sweep never asks the prior function to rescore the same observation.
        let mut observation = View::new(0, []);
        for (state, row) in model.table.rows().iter().enumerate() {
            if rule.uses_priors() {
                offsets.push(priors.len());
            }
            if row.legal().is_empty() {
                continue;
            }
            let invalid = Error::Policy { state };
            rule.validate_for::<f64>(row.legal().len())
                .map_err(|_| invalid)?;
            if rule.uses_priors() {
                observation.state = state;
                row.legal().clone_into(&mut observation.actions);
                let mut live = false;
                for action in row.legal() {
                    let weight = readout.prior(&observation, action);
                    if !weight.is_finite() || weight < 0. {
                        return Err(invalid);
                    }
                    live |= weight > 0.;
                    priors.push(weight);
                }
                if !live {
                    return Err(invalid);
                }
            }
        }
        Ok(Self {
            model,
            readout,
            rule,
            priors,
            offsets,
            scores: Vec::new(),
            weights: Vec::new(),
        })
    }

    fn advance(
        &mut self,
        count: usize,
        gamma: f64,
        values: &mut Vec<f64>,
        next: &mut Vec<f64>,
        mut layers: Option<&mut Vec<ValuePolicy<Lookahead, R>>>,
    ) -> Result<(), Error> {
        let mut fixed = false;
        for _ in 0..count {
            if let Some(output) = &mut layers {
                output.push(
                    self.model
                        .policy(gamma, self.readout.clone(), values.clone()),
                );
            }
            if fixed {
                continue;
            }
            fixed = self.apply(values, gamma, next)? == 0.;
            std::mem::swap(values, next);
            if fixed && layers.is_none() {
                break;
            }
        }
        Ok(())
    }

    fn apply(&mut self, values: &[f64], gamma: f64, next: &mut [f64]) -> Result<f64, Error> {
        let mut residual = 0_f64;
        for (state, (v, &old)) in next.iter_mut().zip(values).enumerate() {
            *v = self.backup(state, values, gamma)?;
            residual = residual.max((*v - old).abs());
        }
        Ok(residual)
    }

    #[inline]
    fn backup(&mut self, state: usize, values: &[f64], gamma: f64) -> Result<f64, Error> {
        let row = self.model.table.rows().get(state).ok_or(Error::Shape)?;
        if row.legal().is_empty() {
            return Ok(0.);
        }
        let branches = arbolearn_mdp::kernel::expand(row, None, gamma, values);
        // Scalar maxima have the same value under either tie rule. Only `value_iteration` requests a winning action.
        if matches!(self.rule, BranchRule::Weighted(rule) if rule.is_greedy()) {
            let (_, q) = crate::root::try_first_max(branches)?.ok_or(Error::Shape)?;
            Ok(q)
        } else {
            self.scores.clear();
            for branch in branches {
                self.scores.push(branch?.1);
            }
            self.weights.resize(self.scores.len(), 0.);
            let prior = if self.rule.uses_priors() {
                let &start = self.offsets.get(state).ok_or(Error::Shape)?;
                Some(
                    self.priors
                        .get(start..start + self.scores.len())
                        .ok_or(Error::Shape)?,
                )
            } else {
                None
            };
            let (value, cost) = self
                .rule
                .write_values(0, &self.scores, None, prior, &mut self.weights)
                .map_err(|_| Error::Policy { state })?;
            // The rounded per-action values determine the rule. For a mixture, evaluate the chosen law over the original chance outcomes so cancellation between actions cannot hide small branch rewards.
            let active = row
                .legal()
                .iter()
                .zip(&self.weights)
                .filter(|&(_, &p)| p > 0.);
            if active.clone().nth(1).is_none() {
                return Ok(value);
            }
            // All these action indices were checked when scoring the row.
            let rows = active.filter_map(|(&a, &p)| Some((p, row.outcomes(a)?)));
            let raw = super::_policy::joint::<false>(rows, gamma, values, 1., (1., 1.))
                .ok_or(Error::NonFinite)?;
            cost.apply(raw).map_err(|_| Error::Policy { state })
        }
    }
}
