//! Draw a local set of actions once per node. The existing recurrent engine searches integer slots.

use super::{Error, Prediction, Proposal, State, predict};
use crate::model::{Evaluator, Input, ModelOutcome, ModelSearch, Prediction as Node, Transition};
use crate::rl::planning::{Lane, Model, PlanError, Planner, Target, choose};
use crate::rl::returns::ReturnPlan;
use crate::rl::{BatchInput, BatchPolicy, Decision, Discrete, Policy, Step, returns::Lambda};
use crate::rng::Rng;
use crate::root::TrainingTargets;
use crate::sampled;
use std::num::{NonZeroU16, NonZeroU32};
use std::rc::Rc;

mod _estimates;
#[cfg(test)]
mod _tests;

/// Turn any proposal into a recurrent model on a fixed number of slots. Every slot refers to one draw at that decision. Two slots may carry identical actions. The simulator must be deterministic. For random dynamics use [`super::SampledPlanner`].
///
/// ```
/// use arbolearn::rl::planning::{Candidates, Generator, Planner};
/// use arbolearn::rl::{Policy, Step};
/// use arbolearn::rng::Rng;
/// use arbolearn::search::Noise;
/// use std::num::NonZeroU16;
///
/// let controls = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
/// let step = |_: &(), a: &f64| Ok::<_, ()>(Step::terminal((), *a));
/// let model = Candidates::new(NonZeroU16::new(2).unwrap(), step, controls);
/// let mut planner = Planner::new(model, 2);
/// planner.spec.noise = Noise::Zero;
/// let decision = planner.proposed().act(&(), &mut Rng::new(7))?;
/// assert_eq!(decision.info.policy.len(), 2);
/// assert!(decision.info.policy.iter().all(|(a, _)| *a <= decision.action));
/// # Ok::<(), arbolearn::rl::planning::PlanError>(())
/// ```
pub struct Candidates<T, M, D, P> {
    pub width: NonZeroU16,
    pub step: T,
    pub model: M,
    pub gamma: f64,
    pub lambda: f64,
    error: Option<Error<D, P>>,
}

// A fresh observation has no pre-existing menu. Its seed fixes this node's draws and an independent stream for each child.
struct Start<'s, S> {
    state: &'s S,
    seed: u64,
    remaining: Option<NonZeroU32>,
}

struct Menu<'s, S, C> {
    state: State<'s, S>,
    draws: Vec<(C, u64)>,
    remaining: Option<NonZeroU32>,
}

// A value-only prediction at the horizon has no successor menu to own.
type Handle<'s, S, C> = Option<Rc<Menu<'s, S, C>>>;
type PredictionRow<'s, S, C> = Node<Handle<'s, S, C>, usize, f64>;
type Response<'s, S, C> = Transition<Handle<'s, S, C>, usize, f64>;

impl<T, M, D, P> Candidates<T, M, D, P> {
    /// Start with full weight on future rewards. Configure allocation, exploration, and play on the enclosing [`Planner`].
    pub fn new<S>(width: NonZeroU16, step: T, model: M) -> Self
    where
        M: Proposal<S, Error = P>,
        T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
    {
        Self {
            width,
            step,
            model,
            gamma: 1.,
            lambda: 1.,
            error: None,
        }
    }

    /// The original cause of [`PlanError::Model`] until the next initial inference.
    pub fn last_error(&self) -> Option<&Error<D, P>> {
        self.error.as_ref()
    }

    fn menu<'s, S>(
        &self,
        state: State<'s, S>,
        seed: u64,
        remaining: Option<NonZeroU32>,
        estimate: Prediction<M::Parameters>,
    ) -> Result<PredictionRow<'s, S, M::Candidate>, Error<D, P>>
    where
        M: Proposal<S, Error = P>,
    {
        let n = usize::from(self.width.get());
        let mut rng = Rng::new(seed);
        let mut children = rng.fork();
        let mut draws = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut best = f64::NEG_INFINITY;
        let obs = state.get();
        for slot in 0..n {
            let candidate = self
                .model
                .draw(obs, &estimate.policy, slot, &mut rng.fork())
                .map_err(Error::Proposal)?;
            let log = self.model.log_weight(obs, &estimate.policy, candidate);
            if log.is_nan() || log == f64::INFINITY {
                return Err(Error::InvalidWeight);
            }
            best = best.max(log);
            weights.push(log);
            draws.push((candidate, children.next_u64()));
        }
        if !best.is_finite() {
            return Err(Error::InvalidWeight);
        }
        let priors = weights
            .into_iter()
            .map(|log| {
                if log == f64::NEG_INFINITY {
                    0.
                } else {
                    ((log - best).exp() as f32).max(f32::MIN_POSITIVE)
                }
            })
            .collect();
        Ok(Node::Decision {
            value: estimate.value,
            player: 0,
            handle: Some(Rc::new(Menu {
                state,
                draws,
                remaining,
            })),
            actions: (0..n).collect(),
            priors,
        })
    }

    fn advance<'s, S>(
        &mut self,
        inputs: &[&Input<Handle<'s, S, M::Candidate>, usize>],
        out: &mut Vec<Response<'s, S, M::Candidate>>,
    ) -> Result<(), Error<D, P>>
    where
        M: Proposal<S, Error = P>,
        T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
    {
        let trace = Lambda::new(self.lambda).map_err(|_| Error::InvalidLambda)?;
        let mut steps = Vec::with_capacity(inputs.len());
        for input in inputs {
            let parent = input
                .parent
                .as_ref()
                .ok_or(sampled::Error::InconsistentInformation)?;
            let &(candidate, seed) = parent
                .draws
                .get(input.action)
                .ok_or(sampled::Error::NoActions)?;
            let action = self.model.action(candidate);
            let step = (self.step)(parent.state.get(), &action).map_err(Error::Dynamics)?;
            super::check_step(&step)?;
            steps.push((step, (seed, parent.remaining)));
        }
        super::_inference::Batch::new(steps, self.gamma, &mut self.model)?.resolve(
            trace,
            out,
            |state, (seed, remaining), prediction| {
                if remaining == Some(NonZeroU32::MIN) {
                    // Keep the live bootstrap after the usual lambda adjustment.
                    // The search verifies the path length before allowing an empty menu.
                    return Ok(Node::Decision {
                        handle: None,
                        player: 0,
                        value: prediction.value,
                        actions: Vec::new(),
                        priors: Vec::new(),
                    });
                }
                let remaining = remaining.and_then(|n| NonZeroU32::new(n.get() - 1));
                self.menu(State::Child(state), seed, remaining, prediction)
            },
        )
    }
}

impl<'s, S, T, M, D, P> Evaluator<Handle<'s, S, M::Candidate>, usize, f64>
    for Candidates<T, M, D, P>
where
    M: Proposal<S, Error = P>,
    T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
{
    fn evaluate(
        &mut self,
        inputs: &[&Input<Handle<'s, S, M::Candidate>, usize>],
        out: &mut Vec<Response<'s, S, M::Candidate>>,
    ) {
        if let Err(error) = self.advance(inputs, out) {
            self.error = Some(error);
        }
    }
}

impl<'s, S, T, M, D, P> Model<Start<'s, S>, usize> for Candidates<T, M, D, P>
where
    M: Proposal<S, Error = P>,
    T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
{
    type Handle = Handle<'s, S, M::Candidate>;
    type Utility = f64;

    fn initial(
        &mut self,
        inputs: &[&Discrete<Start<'s, S>, usize>],
        out: &mut Vec<PredictionRow<'s, S, M::Candidate>>,
    ) {
        self.error = (|| {
            if !(0.0..=1.).contains(&self.gamma) {
                return Err(sampled::Error::InvalidDiscount.into());
            }
            Lambda::new(self.lambda).map_err(|_| Error::InvalidLambda)?;
            let states = inputs.iter().map(|obs| obs.state.state).collect::<Vec<_>>();
            let mut batch = Vec::with_capacity(states.len());
            predict(&mut self.model, &states, &mut batch)?;
            for (input, prediction) in inputs.iter().zip(batch) {
                let Start {
                    state,
                    seed,
                    remaining,
                } = input.state;
                out.push(self.menu(State::Root(state), seed, remaining, prediction)?);
            }
            Ok(())
        })()
        .err();
    }

    fn incomplete_batch(&self) -> PlanError {
        PlanError::Model
    }
}

/// A planner that converts continuous or structured proposals to local integer slots for [`ModelSearch`].
pub struct ProposedPlanner<'a, T, M, D, P> {
    planner: &'a mut Planner<Candidates<T, M, D, P>, usize>,
    horizon: Option<NonZeroU32>,
    returns: Option<&'a ReturnPlan>,
    target: Target,
}

impl<T, M, D, P> Planner<Candidates<T, M, D, P>, usize> {
    /// Use the existing halving, tracking, UCT, or PUCT configuration on a fixed menu per node. Exclusions apply to root slot numbers. The resulting training targets retain the original candidates. The root borrows the observation for the call and each simulated successor owns its state.
    pub fn proposed(&mut self) -> ProposedPlanner<'_, T, M, D, P> {
        ProposedPlanner {
            target: self.target,
            planner: self,
            horizon: None,
            returns: None,
        }
    }
}

type Plans<A, C> = Result<crate::rl::PricedDecisions<A, TrainingTargets<C>>, PlanError>;

impl<'a, T, M, D, P> ProposedPlanner<'a, T, M, D, P> {
    /// Use the [recurrent planner's schedule](crate::rl::planning::ModelPlanner::with_return_plan)
    /// on the generated menu. Leave [`Candidates::lambda`] at one for the fitted schedule alone.
    /// A menu has no chance nodes, so the last active decision depth also caps expansion.
    /// A shorter [`Self::with_horizon`] still takes precedence.
    #[must_use]
    pub fn with_return_plan(mut self, plan: &'a ReturnPlan) -> Self {
        self.returns = Some(plan);
        self
    }

    /// Limit the number of simulated actions per path. A live prediction at the limit supplies its value without drawing another menu.
    #[must_use]
    pub fn with_horizon(mut self, horizon: NonZeroU32) -> Self {
        self.horizon = Some(horizon);
        self
    }

    /// Change the weights of valued slots for training and [`super::Play::Improved`]. Overrides the enclosing planner's rule for this borrow.
    #[must_use]
    pub fn with_rule(self, rule: impl Into<crate::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    /// Override the enclosing planner's teaching target for this borrow.
    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    // Both collection and replay must use the same slot order, root draws, horizon, and noise stream.
    fn inspect<S, R>(
        &mut self,
        inputs: &mut [Lane<'_, S>],
        mut read: impl FnMut(
            usize,
            &M,
            &Menu<'_, S, M::Candidate>,
            ModelOutcome<'_, usize, f64>,
            &[usize],
            &mut Rng,
        ) -> Result<(R, crate::root::PolicyCost), PlanError>,
    ) -> Result<crate::rl::PolicyBatch<R>, PlanError>
    where
        M: Proposal<S, Error = P>,
        T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
    {
        if inputs.is_empty() {
            return Ok(Vec::new().into());
        }
        let width = usize::from(self.planner.evaluator.width.get());
        // Exclusions and missing valuations can reduce the support at readout.
        if let Some(rule) = self.target.branch_rule() {
            rule.validate_for::<f64>(width)
                .map_err(|_| PlanError::InvalidPolicy)?;
        }
        // A menu transition takes exactly one decision. Once no mass
        // remains, retain the bootstrap and skip all unused proposals.
        let last = self
            .returns
            .and_then(|plan| u32::try_from(plan.active().1).ok())
            .and_then(NonZeroU32::new);
        let horizon = self.horizon.into_iter().chain(last).min();
        let starts = inputs
            .iter_mut()
            .map(|lane| {
                Discrete::new(
                    Start {
                        state: lane.observation,
                        seed: lane.rng.next_u64(),
                        remaining: horizon,
                    },
                    (0..width).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        let mut batch = starts
            .iter()
            .zip(inputs.iter_mut())
            .map(|(s, lane)| Lane::new(s, &mut lane.rng))
            .collect::<Vec<_>>();
        let mut planner = self.planner.recurrent();
        if let Some(plan) = self.returns {
            planner = planner.with_return_plan(plan);
        }
        if let Some(horizon) = horizon {
            planner = planner.with_horizon(horizon);
        }
        let session =
            planner.search_with(&mut batch, ModelSearch::new_ordered_value_cutoffs, None)?;
        session
            .trees
            .iter()
            .zip(batch)
            .enumerate()
            .map(|(i, (tree, mut lane))| {
                let menu = tree
                    .root_handle()
                    .and_then(Option::as_deref)
                    .ok_or(PlanError::NoAction)?;
                let result = read(
                    i,
                    &session.model.model,
                    menu,
                    tree.outcome(),
                    &lane.observation.actions,
                    &mut lane.rng,
                )?;
                lane.commit();
                Ok(result)
            })
            .collect()
    }

    fn plan<S>(&mut self, inputs: &mut [Lane<'_, S>]) -> Plans<M::Action, M::Candidate>
    where
        M: Proposal<S, Error = P>,
        T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
    {
        let play = self.planner.play;
        let target = self.target;
        self.inspect(inputs, |_, model, menu, out, slots, rng| {
            let (targets, cost) = super::super::targets(&out, target)?;
            let chosen = choose(play, &out, Some(target), targets, slots, rng)?;
            let action = model.action(menu.candidate(chosen.action)?);
            let policy = chosen
                .info
                .policy
                .into_iter()
                .map(|(i, p)| Ok((menu.candidate(i)?, p)))
                .collect::<Result<_, PlanError>>()?;
            Ok((
                Decision {
                    action,
                    info: TrainingTargets {
                        policy,
                        value: chosen.info.value,
                    },
                },
                cost,
            ))
        })
    }
}

impl<S, C: Copy> Menu<'_, S, C> {
    fn candidate(&self, i: usize) -> Result<C, PlanError> {
        self.draws
            .get(i)
            .map(|&(a, _)| a)
            .ok_or(PlanError::InvalidPolicy)
    }
}

impl<S, T, M, D, P> Policy<S> for ProposedPlanner<'_, T, M, D, P>
where
    M: Proposal<S, Error = P>,
    T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = PlanError;

    fn act(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, PlanError> {
        self.act_with_cost(state, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        Lane::one(state, rng, PlanError::NoAction, |lanes| self.plan(lanes))
    }
}

impl<S, T, M, D, P> BatchPolicy<S> for ProposedPlanner<'_, T, M, D, P>
where
    M: Proposal<S, Error = P>,
    T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<Vec<Decision<Self::Action, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        Lane::batch(inputs, PlanError::NoAction, |lanes| self.plan(lanes))
    }
}
