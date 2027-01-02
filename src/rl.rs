//! Reinforcement learning from interaction.
//!
//! An [`Env`] can be a simulator, a live process, or a game. Only a planner needs a model of future steps. A [`Policy`] sees observations and returns an action with optional training data. [`Runner`] owns the environment and random streams. The caller owns the policy, model, and updates.
//!
//! An episode ends on either [`End::Terminated`] or [`End::Truncated`]. Only termination removes the value of the final observation. Collectors must save that observation before resetting.
//!
//! ## Learn from One Decision per Episode
//!
//! The environment pays for choosing arm 1. A time limit is unnecessary because both actions terminate.
//!
//! ```
//! use arbolearn::rl::{Discrete, Env, Runner, Step, evaluate};
//! use arbolearn::rl::control::{EpsilonGreedy, QTable};
//! use arbolearn::rng::Rng;
//! use std::convert::Infallible;
//!
//! struct Choice;
//! impl Env for Choice {
//!     type Observation = Discrete<(), u8>;
//!     type Action = u8;
//!     type Reward = f64;
//!     type Error = Infallible;
//!
//!     fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, Infallible> {
//!         Ok(Discrete::new((), [0, 1]))
//!     }
//!     fn step(&mut self, arm: &u8, _: &mut Rng) -> Result<Step<Self::Observation>, Infallible> {
//!         Ok(Step::terminal(Discrete::new((), []), f64::from(*arm == 1)))
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut runner = Runner::new(Choice, 73);
//! let mut table = QTable::default();
//! for _ in 0..100 {
//!     let row = runner.step(&mut table.policy(EpsilonGreedy::UNIFORM))?;
//!     table.q_learning(&row, 0.1, 1.0)?;
//! }
//! let mut greedy = table.policy(EpsilonGreedy::GREEDY);
//! let report = evaluate(Choice, &mut greedy, 17, 20, 1)?;
//! assert_eq!(report.mean_reward(), 1.0);
//! # Ok(())
//! # }
//! ```
//!
//! Use [`collect_batch_with`] or [`RunnerPool::with_capture`] to save information that only becomes available after an action, such as its duration. This keeps the information with the decision that produced it, even when a lane resets in the next round.
//!
//! For larger tasks, collect with [`step_batch`], [`collect_batch`], or [`RunnerPool`], prepare [`returns`] in time order, then train using [`training`]. Use [`mdp`] for finite models and value iteration. For continuous state, [`linear::Linear`] fits a small predictor from one pass over stored features. A [`Simulator`] turns a reset function and a transition function into an environment. Compare controllers on matching validation runs with [`select_by_return`]. With the `search` feature, the `planning` module turns a search into a policy. [`evolution`] optimizes a small policy directly from episode scores.

use crate::rng::Rng;

mod _costs;
pub use _costs::PolicyBatch;

/// A policy decision and the cost applied at the current state.
pub type PricedDecision<A, I> = (Decision<A, I>, crate::root::PolicyCost);

/// Decisions and their current state costs in input order.
pub type PricedDecisions<A, I> = PolicyBatch<Decision<A, I>>;
mod _evaluation;
mod _replay;
mod _runner;
mod _simulator;
pub use _simulator::{SimulationError, Simulator};
pub mod control;
pub mod evolution;
pub mod latent;
pub mod mdp;
pub mod options;
#[cfg(feature = "search")]
pub mod planning;
pub mod returns;
pub mod state;
pub mod training;
pub mod wrappers;

pub use crate::learning::linear;
pub use crate::utility::ActionEstimate;

/// A borrowed decision from a recorded trajectory. For a final bootstrap only the observation and seed are needed. For a planner give the seed of the action stream, as in [`reanalyze`].
#[derive(Debug)]
pub struct ActionQuery<'a, O, A> {
    pub seed: u64,
    pub observation: &'a O,
    pub action: Option<&'a A>,
}

// The query contains only shared references. Even a non-clonable observation can be evaluated by multiple teachers.
impl<O, A> Copy for ActionQuery<'_, O, A> {}
impl<O, A> Clone for ActionQuery<'_, O, A> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Evaluate a fixed target policy on recorded actions. This can be a table, a search with a fresh root per query, or a batch function. No new action is sampled.
pub trait ActionEvaluator<O, A, R = f64> {
    type Error;

    /// Return one estimate per query in order. Use [`ActionEstimate::bootstrap`] for a query without an action.
    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<Vec<ActionEstimate<R>>, Self::Error>;

    /// Also expose any decision costs already charged to the baseline,
    /// even for a state-only query. A consumer charges a reward only
    /// when the state actually supplied a decision.
    /// State traces apply the same costs to sampled rewards. Ordinary
    /// Q estimates and action traces exclude the current decision cost.
    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<PolicyBatch<ActionEstimate<R>>, Self::Error> {
        self.evaluate_actions(queries).map(PolicyBatch::from)
    }
}

impl<O, A, R, E, F> ActionEvaluator<O, A, R> for F
where
    F: FnMut(&[ActionQuery<'_, O, A>]) -> Result<Vec<ActionEstimate<R>>, E>,
{
    type Error = E;
    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<Vec<ActionEstimate<R>>, E> {
        self(queries)
    }
}
/// A critic baseline and the target probability of a recorded action. For a final bootstrap the probability is unused. Compare [`ActionEstimate`] when a critic can also evaluate an individual branch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyEstimate<R = f64> {
    pub value: R,
    pub probability: f64,
}

impl<R> From<ActionEstimate<R>> for PolicyEstimate<R> {
    fn from(action: ActionEstimate<R>) -> Self {
        Self {
            value: action.value,
            probability: action.probability,
        }
    }
}

/// Evaluate the state and the probability of a recorded action without requiring its Q. Suitable for [`returns::reanalyze_vtrace`] and [`returns::bootstrap_returns`]. The result type `E` is normally [`PolicyEstimate`]. Every [`ActionEvaluator`] provides this interface with `E = ActionEstimate<R>`, keeping its original result buffer. A consumer that only needs the policy can accept any `E: Into<PolicyEstimate<R>>`.
pub trait PolicyEvaluator<O, A, E = PolicyEstimate> {
    type Error;

    /// Supply one estimate per query in order. A query without an action needs only a state value.
    fn evaluate_policy(&mut self, queries: &[ActionQuery<'_, O, A>])
    -> Result<Vec<E>, Self::Error>;

    /// Supply the cost included in each state estimate for
    /// [`returns::reanalyze_vtrace`], even without a queried action.
    /// A state may be used as a bootstrap or mixed with an external
    /// controller. The default assumes zero costs.
    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<PolicyBatch<E>, Self::Error> {
        self.evaluate_policy(queries).map(PolicyBatch::from)
    }
}

impl<O, A, R, T: ActionEvaluator<O, A, R> + ?Sized> PolicyEvaluator<O, A, ActionEstimate<R>> for T {
    type Error = T::Error;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<Vec<ActionEstimate<R>>, Self::Error> {
        self.evaluate_actions(queries)
    }

    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<PolicyBatch<ActionEstimate<R>>, Self::Error> {
        self.evaluate_action_costs(queries)
    }
}

pub use wrappers::EnvExt;

pub use _evaluation::{
    Comparison, CrossResult, Crossed, Episode, EpisodeResult, EpisodeStart, EvalError, EvalResult,
    Intervention, PairError, PairedEpisodes, Report, Selection, SelectionError, SharedEpisodes,
    evaluate, evaluate_batch, evaluate_batch_until, evaluate_batch_with, evaluate_with,
    select_by_return,
};
#[cfg(feature = "search")]
pub use _evaluation::{HalvingBudget, HalvingSelection, select_by_halving};
pub use _replay::{Admission, Replay, Reservoir, Sequence};
pub use _runner::{
    BatchError, BatchInput, BatchPolicy, BatchSample, PerLane, PoolError, RunError, Runner,
    RunnerPool, Sample, WorkerError, collect_batch, collect_batch_with, reanalyze,
    reanalyze_in_batches, step_batch,
};

/// An environment that can reset and take real steps. Its internal state can stay hidden and need not implement `Clone`.
pub trait Env {
    /// Data visible to the policy, including any action constraints.
    type Observation;
    /// A control, which may be continuous, structured, or chosen from a finite set.
    type Action;
    /// A scalar for single-agent tasks or a vector in fixed player coordinates.
    type Reward;
    /// Use [`std::convert::Infallible`] for environments without failure modes.
    type Error;

    /// Starts an episode and returns its first actionable observation.
    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error>;

    /// Undiscounted total for the most recent successful step, when a
    /// single decision combined several rewards. Evaluation asks before
    /// another step or reset. The default uses [`Step::reward`].
    ///
    /// Wrappers that leave rewards unchanged should forward this method.
    /// A wrapper that replaces the reward defines a new score. Return a
    /// [`crate::utility::Continuation`] to retain rounding corrections
    /// across decision boundaries. Search and training still use [`Step`].
    fn step_reward_sum(&self) -> Option<crate::utility::Continuation<Self::Reward>> {
        None
    }

    /// Applies one action. Return the final observation on an episode boundary. Leave resetting to the caller.
    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error>;
}

/// The boundary after an action. Termination takes precedence when a time limit coincides with a terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Continue from the next observation.
    Continuing,
    /// The task has ended. The last reward includes any terminal payoff.
    Terminated,
    /// Collection ended early. The next observation still has a continuation value.
    Truncated,
}

impl End {
    /// Whether the environment must be reset before taking another action.
    #[must_use]
    pub fn done(self) -> bool {
        self != Self::Continuing
    }
}

/// An observation with its current legal actions in policy order. Each action must appear once. A terminal observation can have an empty action list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Discrete<S, A> {
    pub state: S,
    pub actions: Vec<A>,
}

impl<S, A> Discrete<S, A> {
    pub fn new(state: S, actions: impl Into<Vec<A>>) -> Self {
        Self {
            state,
            actions: actions.into(),
        }
    }
}

/// The observed result of one action. A task discount and a learner's discount multiply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step<O, R = f64> {
    /// The observation reached by the action, before any reset.
    pub observation: O,
    /// Immediate reward, including the final payoff on termination.
    pub reward: R,
    /// Task discount in `[0, 1]`. Use [`Self::continuation`] when computing a target.
    pub discount: f64,
    /// What happened to the episode.
    pub end: End,
}

impl<O, R> Step<O, R> {
    /// An ordinary step with full continuation.
    pub fn new(observation: O, reward: R) -> Self {
        Self {
            observation,
            reward,
            discount: 1.0,
            end: End::Continuing,
        }
    }

    /// The final step of a naturally completed episode.
    pub fn terminal(observation: O, reward: R) -> Self {
        Self {
            observation,
            reward,
            discount: 0.0,
            end: End::Terminated,
        }
    }

    /// Transform the actual successor while preserving the reward and boundary.
    pub fn map_observation<T>(self, map: impl FnOnce(O) -> T) -> Step<T, R> {
        Step {
            observation: map(self.observation),
            reward: self.reward,
            discount: self.discount,
            end: self.end,
        }
    }

    /// Transform the reward while preserving the observation and boundary.
    pub fn map_reward<T>(self, map: impl FnOnce(R) -> T) -> Step<O, T> {
        Step {
            observation: self.observation,
            reward: map(self.reward),
            discount: self.discount,
            end: self.end,
        }
    }

    /// Multiplier for the value of the successor. Time limits preserve it.
    #[must_use]
    pub fn continuation(&self) -> f64 {
        if self.end == End::Terminated {
            0.0
        } else {
            self.discount
        }
    }
}

impl<O, R: crate::utility::Utility> Step<O, R> {
    fn score(&self, env: &impl Env<Reward = R>) -> crate::utility::Continuation<R> {
        env.step_reward_sum()
            .unwrap_or_else(|| crate::utility::Continuation::new(self.reward))
    }

    fn raw_edge(&self) -> crate::utility::Backup<R> {
        crate::utility::Backup {
            reward: self.reward,
            discount: self.discount,
        }
    }

    /// The backup through this real or simulated step, including the learner's discount.
    /// Use `gamma = 1.0` when another caller will apply that factor. Termination pays the reward once. Truncation keeps the value of the actual final observation.
    ///
    /// Both `gamma` and [`Self::discount`] must be finite and in `[0, 1]`.
    #[inline]
    pub fn backup(&self, gamma: f64) -> crate::utility::Backup<R> {
        crate::utility::Backup {
            reward: self.reward,
            discount: gamma * self.continuation(),
        }
    }
}

/// One action and the data that the policy wants to store with it, such as a log probability or search targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision<A, I = ()> {
    pub action: A,
    pub info: I,
}

impl<A> Decision<A> {
    /// An action without extra training data.
    pub fn new(action: A) -> Self {
        Self { action, info: () }
    }
}

/// A decision rule. Every call sees only the current observation and its own random stream.
pub trait Policy<O> {
    type Action;
    type Info;
    type Error;

    /// Selects an action or rejects an observation before the environment moves.
    fn act(
        &mut self,
        observation: &O,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error>;

    /// Return the decision and the charge already included in its value.
    /// Adapters that replace the value, such as [`control::PolicyWithCritic`],
    /// need this charge to preserve the actor's objective. Override this
    /// method for a regularized decision. The default charge is zero.
    ///
    /// # Errors
    ///
    /// As for [`Self::act`].
    fn act_with_cost(
        &mut self,
        observation: &O,
        rng: &mut Rng,
    ) -> Result<PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.act(observation, rng)
            .map(|decision| (decision, crate::root::PolicyCost::default()))
    }

    /// Called once before the first decision of a new episode. Recurrent policies can clear their memory here.
    fn reset(&mut self) {}
}

impl<O, A, I, E, F> Policy<O> for F
where
    F: FnMut(&O, &mut Rng) -> Result<Decision<A, I>, E>,
{
    type Action = A;
    type Info = I;
    type Error = E;

    fn act(&mut self, observation: &O, rng: &mut Rng) -> Result<Decision<A, I>, E> {
        self(observation, rng)
    }
}

// Share the scalar decision path for policies with no mutable lane state. Each row already carries its own random stream.
fn act_rows<O, A, I, E>(
    policy: &mut impl Policy<O, Action = A, Info = I, Error = E>,
    inputs: &mut [BatchInput<O>],
) -> Result<Vec<Decision<A, I>>, E> {
    inputs
        .iter_mut()
        .map(|input| {
            let (obs, rng) = input.parts();
            policy.act(obs, rng)
        })
        .collect()
}

/// A complete training row. The policy sees `observation` and the learner also sees `next.observation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition<O, A, R = f64, I = ()> {
    pub observation: O,
    pub action: A,
    pub info: I,
    pub next: Step<O, R>,
}
