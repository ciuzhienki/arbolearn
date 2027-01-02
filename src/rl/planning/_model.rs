//! Run a fresh search from an observation without copying or advancing its environment.

use super::{Lane, PlanError, Planner, TargetDecision, masked_spec};
use crate::model::{self, ModelSearch, Prediction};
use crate::rl::{BatchInput, BatchPolicy, Discrete, Policy, control::Scorer, returns::ReturnPlan};
use crate::rng::Rng;
use crate::root::TreeRule;
use crate::search::{Error, TrainingTargets};
use crate::utility::Utility;
use std::fmt::Debug;
use std::num::NonZeroU32;

#[cfg(test)]
mod _tests;

/// Initial inference for a recurrent [`model::Evaluator`]. Each prediction owns one handle, except at a terminal. Store any history needed to initialize the model in `S`.
///
/// An initial decision may list a superset of the live actions. The planner excludes the other actions at the root. Further predictions use the model's own actions and may include chance afterstates.
pub trait Model<S, A>: model::Evaluator<Self::Handle, A, Self::Utility> {
    type Handle: Clone;
    type Utility: Utility;

    /// Append one decision per observation in order. The output buffer arrives empty. With a [batch limit](Planner::with_batch_limit), this may run several times before the first recurrent call. Previously issued handles must remain valid until released.
    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    );

    /// Explain a short or oversized inference batch. A fallible simulator can return early, keep its error, and report [`PlanError::Model`] here.
    fn incomplete_batch(&self) -> PlanError {
        PlanError::Search(Error::EvaluationCount)
    }

    /// Retire a prediction after the batch, including on validation errors and unwinding. Implement this for pool indices. Reference-counted states can rely on the default drop. This hook must not panic.
    fn release(&mut self, _handle: Self::Handle) {}
}

/// A borrowed planner for a learned or simulated model. Construct with [`Planner::recurrent`].
pub struct ModelPlanner<'a, M, A> {
    pub(super) planner: &'a mut Planner<M, A>,
    horizon: model::Horizon,
    returns: Option<&'a ReturnPlan>,
}

impl<'a, M, A> ModelPlanner<'a, M, A> {
    /// Bootstrap each simulated path with the conditional continuation weights of a frozen [return plan](ReturnPlan).
    /// Each fresh tree starts at decision depth zero. Chance afterstates consume no decisions.
    /// The first visit still uses the child's estimate. Later visits can propagate a deeper
    /// estimate only to the extent allowed by [`ReturnPlan::lambda`].
    ///
    /// This changes the stored rewards and discounts, including those seen by [`Self::inspect`]
    /// and [`Self::revalued`]. It does not stop search. [`Self::with_horizon`] separately
    /// caps simulated transitions. [A decision limit](Self::with_decision_horizon)
    /// permits intervening chance outcomes. Use the original model here.
    /// Wrapping it in [`super::LambdaModel`] as well would apply two discounts.
    #[must_use]
    pub fn with_return_plan(mut self, plan: &'a ReturnPlan) -> Self {
        self.returns = Some(plan);
        self
    }

    /// Limit each fresh tree to this many simulated transitions, including chance outcomes. A cutoff uses the model value. The visit budget still controls allocation among actions. See [`ModelSearch::new_with_horizon`].
    #[must_use]
    pub fn with_horizon(mut self, horizon: NonZeroU32) -> Self {
        self.horizon.transitions = Some(horizon.get());
        self
    }

    /// Stop at the next decision after `horizon` simulated moves. A move
    /// may have several chance outcomes before it reaches that decision.
    /// The model still predicts and validates the boundary state. Its value
    /// is fixed for the rest of this search. Real terminals stay terminal.
    ///
    /// Combine with [a transition limit](Self::with_horizon) to bound
    /// long chance chains. Whichever limit is reached first applies.
    /// With a [return plan](Self::with_return_plan), cutting at the last
    /// positive horizon can avoid predictions whose value has zero weight.
    /// Removing those visits can still change the estimated noise, visit
    /// allocation and final recommendation.
    #[must_use]
    pub fn with_decision_horizon(mut self, horizon: NonZeroU32) -> Self {
        self.horizon.decisions = Some(horizon.get());
        self
    }
}

impl<M, A> Planner<M, A> {
    /// Use the evaluator as a recurrent [`Model`]. Every call starts from new initial predictions. All trees in the batch share initial and recurrent inference.
    pub fn recurrent(&mut self) -> ModelPlanner<'_, M, A> {
        ModelPlanner {
            planner: self,
            horizon: model::Horizon::default(),
            returns: None,
        }
    }
}

pub(super) fn retire<S, A, M: Model<S, A>>(
    model: &mut M,
    prediction: Prediction<M::Handle, A, M::Utility>,
) {
    match prediction {
        Prediction::Decision { handle, .. } | Prediction::Chance { handle, .. } => {
            model.release(handle)
        }
        Prediction::Terminal(_) => {}
    }
}

// Both callers retire every root in `out`, including during unwinding. Guard the smaller buffer separately until a complete chunk transfers to them.
pub(super) fn initial<S, A, M: Model<S, A>>(
    model: &mut M,
    observations: &[&Discrete<S, A>],
    out: &mut Vec<Prediction<M::Handle, A, M::Utility>>,
    limit: usize,
) -> Result<(), PlanError> {
    if observations.len() <= limit {
        model.initial(observations, out);
        return if out.len() == observations.len() {
            Ok(())
        } else {
            Err(model.incomplete_batch())
        };
    }

    struct Chunk<'a, S, A, M: Model<S, A>> {
        model: &'a mut M,
        rows: Vec<Prediction<M::Handle, A, M::Utility>>,
    }
    impl<S, A, M: Model<S, A>> Drop for Chunk<'_, S, A, M> {
        fn drop(&mut self) {
            for row in self.rows.drain(..) {
                retire(self.model, row);
            }
        }
    }
    let mut chunk = Chunk {
        model,
        rows: Vec::with_capacity(limit),
    };
    for group in observations.chunks(limit) {
        chunk.model.initial(group, &mut chunk.rows);
        if chunk.rows.len() != group.len() {
            return Err(chunk.model.incomplete_batch());
        }
        out.append(&mut chunk.rows);
    }
    Ok(())
}

// The pending roots own their slots until a tree takes over. Guard both sets before invoking user code.
pub(super) struct Session<'a, S, A: Copy + Eq + Debug, M: Model<S, A>> {
    pub(super) model: &'a mut M,
    pending: Vec<Prediction<M::Handle, A, M::Utility>>,
    pub(super) trees: Vec<ModelSearch<M::Handle, A, M::Utility>>,
}

impl<S, A: Copy + Eq + Debug, M: Model<S, A>> Drop for Session<'_, S, A, M> {
    fn drop(&mut self) {
        for root in self.pending.drain(..) {
            retire(self.model, root);
        }
        for tree in self.trees.drain(..) {
            for handle in tree.into_handles() {
                self.model.release(handle);
            }
        }
    }
}

impl<M, A: Copy + Eq + Debug> ModelPlanner<'_, M, A> {
    /// Inspect each finished tree in a batch before its handles retire. Use the same seeds as [`crate::rl::reanalyze`] to compare search evidence on the same observations. The callback sees the raw outcome before a teaching rule or play mode is applied. Its default targets may include excluded slots with zero probability. The policy interface removes slots absent from the observation. It can return an owned summary or a value borrowed from the observation.
    ///
    /// The search runs once for the full batch. No observation clones are needed. Callbacks execute in input order only after every tree has completed. On failure the planner still retires every transferred handle.
    ///
    /// # Errors
    ///
    /// Rejects invalid observations, predictions, and search settings as in [`Policy::act`].
    pub fn inspect<'a, S: 'a, R>(
        &mut self,
        roots: impl IntoIterator<Item = (u64, &'a Discrete<S, A>)>,
        mut read: impl FnMut(&'a Discrete<S, A>, model::ModelOutcome<'_, A, M::Utility>) -> R,
    ) -> Result<Vec<R>, PlanError>
    where
        A: 'a,
        M: Model<S, A>,
    {
        let mut inputs = roots
            .into_iter()
            .map(|(seed, obs)| Lane::seeded(obs, seed))
            .collect::<Vec<_>>();
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let session = self.search(&mut inputs)?;
        Ok(inputs
            .into_iter()
            .zip(&session.trees)
            .map(|(lane, tree)| read(lane.observation, tree.outcome()))
            .collect())
    }

    /// Take a fresh search as a batched action scorer. Back up the visited subtree under `interior` with [`model::ModelOutcome::revalue`]. Every observed action outside `spec.exclude` must have a completed visit. A missing visit fails with [`PlanError::NoAction`]. The scores follow observation order and the same seed is used for each root. The planner's play and target settings do not enter this calculation.
    ///
    /// Enable [`crate::search::Config::search_single_action`] for forced moves.
    /// Use [`crate::rl::control::ValuePolicy`] to choose a separate rule at the root. A root visit rule then means one observation per score, as for [`super::OneStep`]. To weight by the actual search counts, read the branches in [`Self::inspect`].
    ///
    /// ```
    /// use arbolearn::rl::{Discrete,Policy,control::ValuePolicy,planning::{ActionValues,Planner}};
    /// use arbolearn::{root::Rule, rng::Rng, search::Noise};
    /// let mut planner=Planner::new(ActionValues::new(|_:&(), a:u8| f64::from(a)), 2);
    /// planner.spec.noise=Noise::Zero;
    /// let scores=planner.recurrent().revalued(Rule::GREEDY, 7);
    /// let mut actor=ValuePolicy::new(scores, Rule::EpsilonGreedy(0.2));
    /// let choice=actor.act(&Discrete::new((),[1,0]), &mut Rng::new(1))?;
    /// assert_eq!(choice.info.policy,[(1,0.9),(0,0.1)]);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    pub fn revalued<S>(
        mut self,
        interior: impl Into<TreeRule>,
        seed: u64,
    ) -> impl Scorer<Discrete<S, A>, Action = A, Utility = M::Utility, Error = PlanError>
    where
        M: Model<S, A>,
    {
        let interior = interior.into();
        move |observations: &[&Discrete<S, A>]| {
            interior
                .check_for::<M::Utility>()
                .map_err(|_| PlanError::InvalidPolicy)?;
            self.inspect(observations.iter().map(|&obs| (seed, obs)), |obs, out| {
                super::_revalued::scores(&obs.actions, out, interior)
            })?
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
        }
    }

    pub(super) fn search<S>(
        &mut self,
        inputs: &mut [Lane<'_, Discrete<S, A>>],
    ) -> Result<Session<'_, S, A, M>, PlanError>
    where
        M: Model<S, A>,
    {
        self.search_with(inputs, ModelSearch::new, None)
    }

    pub(super) fn search_with<S>(
        &mut self,
        inputs: &mut [Lane<'_, Discrete<S, A>>],
        build: impl Fn(
            &Prediction<M::Handle, A, M::Utility>,
            crate::search::Config,
        ) -> Result<ModelSearch<M::Handle, A, M::Utility>, Error>,
        first: Option<NonZeroU32>,
    ) -> Result<Session<'_, S, A, M>, PlanError>
    where
        M: Model<S, A>,
    {
        let planner = &mut *self.planner;
        if planner.spec.budget.is_none() {
            return Err(PlanError::Unbounded);
        }
        if inputs
            .iter()
            .any(|lane| lane.observation.actions.is_empty())
        {
            return Err(PlanError::NoAction);
        }
        let observations: Vec<_> = inputs.iter().map(|lane| lane.observation).collect();
        let limit = planner.limit();
        let mut session = Session {
            model: &mut planner.evaluator,
            pending: Vec::with_capacity(inputs.len()),
            trees: Vec::with_capacity(inputs.len()),
        };
        initial(session.model, &observations, &mut session.pending, limit)?;
        session.pending.reverse();
        for lane in inputs {
            let root = session
                .pending
                .last()
                .ok_or(PlanError::Search(Error::EvaluationCount))?;
            let Prediction::Decision { actions, .. } = root else {
                // Decision roots are checked by the tree constructor. Check
                // other predictions before reporting a missing decision.
                root.check().map_err(PlanError::Search)?;
                return Err(PlanError::NoAction);
            };
            let spec = masked_spec(&planner.spec, &lane.observation.actions, actions)?;
            let mut config = planner.config;
            config.seed ^= lane.rng.next_u64();
            let mut tree = build(root, config).map_err(PlanError::Search)?;
            tree.set_initial_limits(self.horizon);
            match first {
                Some(k) => tree.begin_with_checkpoints(spec, k),
                None => tree.begin(spec),
            }
            .map_err(PlanError::Search)?;
            session.trees.push(tree);
            session.pending.pop();
        }
        let adjust = self.returns.map(|plan| {
            move |tree: &ModelSearch<_, _, _>, token, step: &mut model::Transition<_, _, _>| {
                super::_lambda::adjust(step, || tree.decision_depth(token).map(|d| plan.lambda(d)));
            }
        });
        model::plan(
            &mut session.trees,
            session.model,
            planner.packet,
            limit,
            adjust.as_ref().map(|f| f as &_),
        )
        .map_err(|error| match error {
            Error::EvaluationCount => session.model.incomplete_batch(),
            other => PlanError::Search(other),
        })?;
        Ok(session)
    }

    pub(super) fn plan<S>(
        &mut self,
        inputs: &mut [Lane<'_, Discrete<S, A>>],
        policy: Option<impl crate::search::TreeReader + Copy>,
    ) -> Result<crate::rl::PolicyBatch<TargetDecision<A, M::Utility>>, PlanError>
    where
        M: Model<S, A>,
    {
        self.plan_with(inputs, policy, |_, _, decision| Ok(decision.action))
    }

    pub(super) fn plan_with<S>(
        &mut self,
        inputs: &mut [Lane<'_, Discrete<S, A>>],
        policy: Option<impl crate::search::TreeReader + Copy>,
        mut review: impl FnMut(
            &Discrete<S, A>,
            &ModelSearch<M::Handle, A, M::Utility>,
            &TargetDecision<A, M::Utility>,
        ) -> Result<A, PlanError>,
    ) -> Result<crate::rl::PolicyBatch<TargetDecision<A, M::Utility>>, PlanError>
    where
        M: Model<S, A>,
    {
        if inputs.is_empty() {
            return Ok(Vec::new().into());
        }
        let readout = self.planner.readout::<M::Utility, _>(policy)?;
        let session = self.search_with(inputs, ModelSearch::new, readout.first_checkpoint())?;
        if inputs.len() != session.trees.len() {
            return Err(PlanError::Search(Error::EvaluationCount));
        }
        inputs
            .iter_mut()
            .zip(&session.trees)
            .map(|(lane, tree)| {
                let (mut decision, cost) = readout.decide(lane, tree.outcome())?;
                let action = review(lane.observation, tree, &decision)?;
                if action != decision.action {
                    if !tree.outcome().allows(action) {
                        return Err(PlanError::InvalidPolicy);
                    }
                    decision.action = action;
                }
                Ok((decision, cost))
            })
            .collect()
    }
}

impl<S, A: Copy + Eq + Debug, M: Model<S, A>> Policy<Discrete<S, A>> for ModelPlanner<'_, M, A> {
    type Action = A;
    type Info = TrainingTargets<A, M::Utility>;
    type Error = PlanError;

    fn act(
        &mut self,
        observation: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<TargetDecision<A, M::Utility>, PlanError> {
        self.act_with_cost(observation, rng)
            .map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        observation: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        Lane::one(observation, rng, PlanError::NoAction, |lanes| {
            self.plan(lanes, None::<crate::root::TreeReadout>)
        })
    }
}

impl<S, A: Copy + Eq + Debug, M: Model<S, A>> BatchPolicy<Discrete<S, A>>
    for ModelPlanner<'_, M, A>
{
    type Action = A;
    type Info = TrainingTargets<A, M::Utility>;
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<TargetDecision<A, M::Utility>>, PlanError> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        Lane::batch(inputs, PlanError::NoAction, |lanes| {
            self.plan(lanes, None::<crate::root::TreeReadout>)
        })
    }
}
