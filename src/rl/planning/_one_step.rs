//! Complete depth-one search. Issue exactly one transition per eligible action and stop at each child prediction. Borrow the root handles and write Q directly in observation order, without a node or visit arena.

use super::{_model::retire, Model, PlanError, check_observed};
use crate::model::{Input, Prediction, Transition};
pub use crate::rl::control::Scores as OneStepValues;
use crate::rl::{BatchInput, BatchPolicy, Decision, Discrete, Policy};
use crate::rng::Rng;
use crate::root::{Branch, BranchRule, TreeEvaluation};
use crate::search::Error;
use crate::utility::{Player, Utility};

mod selected;

impl<A, U: Utility> OneStepValues<A, U> {
    /// Apply a Boltzmann policy to the acting player's coordinate, preserving observation order and the minimum weight for single-precision search priors.
    ///
    /// # Errors
    ///
    /// Rejects an empty row, an unknown player, or a non-finite return for any player.
    pub fn probabilities(
        &self,
        rule: crate::rl::control::Boltzmann,
    ) -> Result<Vec<f64>, PlanError> {
        if self.player >= U::PLAYERS {
            return Err(PlanError::InvalidPolicy);
        }
        let mut values = Vec::with_capacity(self.values.len());
        for (_, value) in &self.values {
            if !crate::root::finite(*value) {
                return Err(PlanError::InvalidPolicy);
            }
            values.push(value.of(self.player));
        }
        rule.normalize(&mut values)
            .map_err(|_| PlanError::InvalidPolicy)?;
        Ok(values)
    }
}

impl<S, A: Copy + Eq, M: Model<S, A>, X: AsRef<[A]>> crate::rl::control::Scorer<Discrete<S, A>>
    for OneStep<'_, M, X>
{
    type Action = A;
    type Utility = M::Utility;
    type Error = PlanError;

    fn scores(
        &mut self,
        observations: &[&Discrete<S, A>],
    ) -> Result<Vec<OneStepValues<A, M::Utility>>, PlanError> {
        self.values(observations)
    }
}

// The standalone constructor stays generic over all action types supported by the model.
#[doc(hidden)]
pub struct NoExclusions;

impl<A> AsRef<[A]> for NoExclusions {
    fn as_ref(&self) -> &[A] {
        &[]
    }
}

/// Evaluate every live action once with the same [`Model`] used in search.
/// [`Self::new`] uses all observed actions. [`super::Planner::one_step`] also applies the planner's root exclusions. The model sees the original observation.
/// Use [`Policy`] or [`BatchPolicy`] for a greedy decision, [`Self::values`] for Q, or [`Self::evaluate`] to compute a tree policy and its training targets.
/// Use [`Self::values_at`] when each root needs only a subset of its actions.
/// The greedy decision ignores priors, visit allocation, and exploration noise.
/// A chance prediction supplies its afterstate value, without sampling another edge.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, Step, planning::{Deterministic, OneStep}};
/// use arbolearn::rng::Rng;
///
/// let mut model = Deterministic::new(0.9,
///     |s: &i32, a: i32| Ok::<_, ()>(Step::new(Discrete::new(s + a, [-1, 1]), -1.0)),
///     |obs| f64::from(obs.state))?;
/// let mut policy = OneStep::new(&mut model);
/// let root = Discrete::new(1, [-1, 1]);
/// let decision = policy.act(&root, &mut Rng::new(0))?;
/// assert_eq!(decision.info.values, [(-1, -1.0), (1, 0.8)]);
/// assert_eq!(decision.action, 1);
///
/// // Training and replay can share the same two model predictions.
/// let rows = policy.evaluate(&[&root], arbolearn::root::Rule::Argmax)?;
/// assert_eq!(rows[0].targets().policy, [(-1, 0.), (1, 1.)]);
/// let recorded = rows[0].estimate(Some(-1)).unwrap();
/// assert_eq!((recorded.probability, recorded.q), (0., -1.));
/// # Ok::<(), arbolearn::rl::planning::PlanError>(())
/// ```
pub struct OneStep<'a, M, X = NoExclusions> {
    model: &'a mut M,
    limit: usize,
    exclude: X,
}

// Retire outputs even when a user evaluator unwinds half way through a batch.
struct Inference<'a, S, A, M: Model<S, A>> {
    model: &'a mut M,
    roots: Vec<Prediction<M::Handle, A, M::Utility>>,
    outputs: Vec<Transition<M::Handle, A, M::Utility>>,
}

impl<S, A, M: Model<S, A>> Drop for Inference<'_, S, A, M> {
    fn drop(&mut self) {
        for row in self.outputs.drain(..) {
            retire(self.model, row.child);
        }
        for root in self.roots.drain(..) {
            retire(self.model, root);
        }
    }
}

impl<'a, M> OneStep<'a, M> {
    /// Share the model with a planner or agent between calls.
    pub fn new(model: &'a mut M) -> Self {
        Self {
            model,
            limit: usize::MAX,
            exclude: NoExclusions,
        }
    }

    pub(super) fn excluding<A>(self, exclude: &'a [A]) -> OneStep<'a, M, &'a [A]> {
        OneStep {
            model: self.model,
            limit: self.limit,
            exclude,
        }
    }
}

impl<M, X> OneStep<'_, M, X> {
    /// Limit each initial and recurrent inference call to this many rows. Zero means one.
    #[must_use]
    pub fn with_batch_limit(mut self, limit: usize) -> Self {
        self.limit = limit.max(1);
        self
    }

    /// Evaluate in input order. By default all roots share one initial inference.
    /// Each legal action receives one visit. The recurrent requests borrow their root from the initial batch via [`Evaluator::evaluate_borrowed`](crate::model::Evaluator::evaluate_borrowed).
    /// As in a depth-one model search, a chance afterstate uses its prediction.
    ///
    /// # Errors
    ///
    /// Rejects empty or inconsistent masks, malformed model output, and non-finite returns.
    pub fn values<S, A: Copy + Eq>(
        &mut self,
        observations: &[&Discrete<S, A>],
    ) -> Result<Vec<OneStepValues<A, M::Utility>>, PlanError>
    where
        M: Model<S, A>,
        X: AsRef<[A]>,
    {
        self.sweep(
            observations,
            None,
            |player, active, _| OneStepValues {
                player,
                values: active.map(|a| (a, M::Utility::zero())),
            },
            |row| &mut row.values,
            |pair| &mut pair.1,
        )
    }

    /// Back up one visit per eligible action and apply the same root rule as a discrete or sampled tree. Slots and tie breaks follow observation order. A retained tree can have a different order after sorting by prior.
    ///
    /// A prior update conditions the model's **initial** policy on the eligible actions. As in tree search, a mask that leaves no positive weight gives those actions a uniform prior. A visit rule is uniform too, since every action has one visit. No exploration noise is added.
    /// Use [`Self::values`] for raw Q values without a policy or root charge.
    ///
    /// # Errors
    ///
    /// As for [`Self::values`]. An invalid rule, charge, or requested elite count fails before calling the model.
    pub fn evaluate<S, A: Copy + Eq>(
        &mut self,
        observations: &[&Discrete<S, A>],
        rule: impl Into<BranchRule>,
    ) -> Result<Vec<TreeEvaluation<A, M::Utility>>, PlanError>
    where
        M: Model<S, A>,
        X: AsRef<[A]>,
    {
        let rule = rule.into();
        let rows = self.sweep(
            observations,
            Some(rule),
            |player, active, policy| {
                let branches = active.map(|a| Branch::new(a, M::Utility::zero()));
                (player, branches, policy)
            },
            |row| &mut row.1,
            |branch| &mut branch.value,
        )?;
        rows.into_iter()
            .map(|(player, branches, priors)| {
                rule.evaluate_root(player, branches, priors)
                    .map_err(|_| PlanError::InvalidPolicy)
            })
            .collect()
    }

    // Write the recurrent responses straight into the requested output.
    // A greedy call never constructs branches, visits, or a policy vector.
    fn sweep<S, A: Copy + Eq, Row, Slot>(
        &mut self,
        observations: &[&Discrete<S, A>],
        rule: Option<BranchRule>,
        make: impl Fn(Player, Active<'_, A>, Option<Vec<f64>>) -> Row,
        slots_of: impl Fn(&mut Row) -> &mut [Slot],
        payoff: impl Fn(&mut Slot) -> &mut M::Utility,
    ) -> Result<Vec<Row>, PlanError>
    where
        M: Model<S, A>,
        X: AsRef<[A]>,
    {
        if observations.is_empty() {
            if let Some(rule) = rule {
                rule.check_for::<M::Utility>()
                    .map_err(|_| PlanError::InvalidPolicy)?;
            }
            return Ok(Vec::new());
        }
        let exclude = self.exclude.as_ref();
        let active = observations.iter().map(|obs| Active {
            actions: obs.actions.as_slice(),
            exclude,
        });
        let mut slots = 0_usize;
        for row in active.clone() {
            let count = row.len();
            if count == 0 {
                return Err(PlanError::NoAction);
            }
            if let Some(rule) = rule {
                rule.validate_for::<M::Utility>(count)
                    .map_err(|_| PlanError::InvalidPolicy)?;
            }
            slots = slots.saturating_add(count);
        }
        let mut batch = Inference::new(self.model, observations, self.limit)?;

        let mut rows = Vec::with_capacity(observations.len());
        for (row, root) in active.clone().zip(&batch.roots) {
            root.check().map_err(PlanError::Search)?;
            let Prediction::Decision {
                player,
                actions,
                priors,
                ..
            } = root
            else {
                return Err(PlanError::NoAction);
            };
            let policy = if rule.is_some_and(BranchRule::uses_priors) {
                Some(row.prior(actions, priors)?)
            } else {
                check_observed(row.actions, actions)?;
                None
            };
            rows.push(make(*player, row, policy));
        }

        batch.write(
            self.limit,
            slots,
            active.map(Active::iter),
            rows.iter_mut().flat_map(slots_of).map(payoff),
            Transition::check,
        )?;
        Ok(rows)
    }
}

impl<'a, S, A: Copy + Eq, M: Model<S, A>> Inference<'a, S, A, M> {
    fn new(
        model: &'a mut M,
        observations: &[&Discrete<S, A>],
        limit: usize,
    ) -> Result<Self, PlanError> {
        let mut batch = Self {
            model,
            roots: Vec::with_capacity(observations.len()),
            outputs: Vec::new(),
        };
        super::_model::initial(batch.model, observations, &mut batch.roots, limit)?;
        Ok(batch)
    }

    fn write<'b>(
        &mut self,
        limit: usize,
        slots: usize,
        actions: impl Iterator<Item = impl Iterator<Item = A>>,
        mut destinations: impl Iterator<Item = &'b mut M::Utility>,
        check: impl Fn(&Transition<M::Handle, A, M::Utility>) -> Result<(), Error>,
    ) -> Result<(), PlanError>
    where
        M::Utility: 'b,
    {
        // Validate the entire batch before the first transition. Every root above is a decision, so the handles and rows are aligned.
        let mut inputs = self
            .roots
            .iter()
            .filter_map(Prediction::handle)
            .zip(actions)
            .flat_map(|(handle, row)| {
                row.map(move |action| Input {
                    parent: handle,
                    action,
                })
            });
        let mut chunk = Vec::with_capacity(slots.min(limit));
        loop {
            chunk.clear();
            chunk.extend(inputs.by_ref().take(limit));
            if chunk.is_empty() {
                break;
            }
            self.model.evaluate_borrowed(&chunk, &mut self.outputs);
            if self.outputs.len() != chunk.len() {
                return Err(self.model.incomplete_batch());
            }
            for edge in &self.outputs {
                check(edge).map_err(PlanError::Search)?;
                let value = edge.action_value();
                if !crate::root::finite(value) {
                    return Err(PlanError::Search(Error::NonFiniteValue));
                }
                *destinations
                    .next()
                    .ok_or(PlanError::Search(Error::EvaluationCount))? = value;
            }
            for edge in self.outputs.drain(..) {
                retire(self.model, edge.child);
            }
        }
        if destinations.next().is_some() {
            return Err(PlanError::Search(Error::EvaluationCount));
        }
        Ok(())
    }
}

// Keep the original observation for initial prediction and validation. Scan its allowed actions in order without copying or rebuilding the legal menu.
#[derive(Clone, Copy)]
struct Active<'a, A> {
    actions: &'a [A],
    exclude: &'a [A],
}

impl<'a, A: Copy + Eq> Active<'a, A> {
    fn iter(self) -> impl Iterator<Item = A> + 'a {
        self.actions
            .iter()
            .copied()
            .filter(move |a| !self.exclude.contains(a))
    }

    fn len(self) -> usize {
        if self.exclude.is_empty() {
            self.actions.len()
        } else {
            self.iter().count()
        }
    }

    fn map<T>(self, f: impl FnMut(A) -> T) -> Vec<T> {
        let mut output = Vec::with_capacity(self.actions.len());
        output.extend(self.iter().map(f));
        output
    }

    fn prior(self, legal: &[A], priors: &[f32]) -> Result<Vec<f64>, PlanError> {
        let (_, normalize) = crate::search::decision_priors(priors);
        let mut policy = Vec::with_capacity(self.actions.len());
        super::observed_slots(self.actions, legal, |i| {
            let (a, p) = legal
                .get(i)
                .zip(priors.get(i))
                .ok_or(PlanError::Search(Error::InvalidActions))?;
            if !self.exclude.contains(a) {
                policy.push(f64::from(normalize(*p)));
            }
            Ok(())
        })?;
        if policy.iter().all(|&p| p == 0.) {
            policy.fill(1.);
        }
        Ok(policy)
    }
}

type Move<A, U> = Decision<A, OneStepValues<A, U>>;

fn greedy<A: Copy, U: Utility>(info: OneStepValues<A, U>) -> Result<Move<A, U>, PlanError> {
    Ok(Decision {
        action: info.greedy().ok_or(PlanError::NoAction)?,
        info,
    })
}

impl<S, A: Copy + Eq, M: Model<S, A>, X: AsRef<[A]>> Policy<Discrete<S, A>> for OneStep<'_, M, X> {
    type Action = A;
    type Info = OneStepValues<A, M::Utility>;
    type Error = PlanError;

    fn act(&mut self, obs: &Discrete<S, A>, _: &mut Rng) -> Result<Move<A, M::Utility>, PlanError> {
        greedy(self.values(&[obs])?.pop().ok_or(PlanError::NoAction)?)
    }
}

impl<S, A: Copy + Eq, M: Model<S, A>, X: AsRef<[A]>> BatchPolicy<Discrete<S, A>>
    for OneStep<'_, M, X>
{
    type Action = A;
    type Info = OneStepValues<A, M::Utility>;
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<Move<A, M::Utility>>, PlanError> {
        let observations = inputs
            .iter_mut()
            .map(|input| input.parts().0)
            .collect::<Vec<_>>();
        self.values(&observations)?
            .into_iter()
            .map(greedy)
            .collect()
    }
}

#[cfg(test)]
mod _tests;
