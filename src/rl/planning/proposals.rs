//! Plan with generated actions and a simulator. Use double progressive widening for stochastic dynamics or [`crate::sampled::Widening::ONE`] on outcomes for deterministic models.

use super::{Play, Target};
use crate::rl::{Decision, End, Step, returns::Lambda};
use crate::rng::Rng;
use crate::root::{self, Rule, TrainingTargets};
use crate::sampled::{self, Outcome, Tree, TreeConfig};
use std::convert::Infallible;

mod _enumerated;
mod _fixed;
mod _inference;
mod _leaf;
pub use _leaf::LeafProposal;
mod _policy;
pub use _policy::{PooledPlanner, SampledPolicy};
mod _rollout;
mod _search;
mod _sweep;
pub use _enumerated::Enumerated;
pub use _fixed::{Candidates, ProposedPlanner};
pub use _rollout::{RolloutPlan, Trial};
#[cfg(test)]
mod _tests;

/// Frozen guidance for one decision. The value is the remaining return from this state. The policy can hold the parameters of any sampler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction<P> {
    pub policy: P,
    pub value: f64,
}

/// A batched value estimate and an action generator. Draw only when a slot opens. Each candidate counts once, even when the same action appears twice.
///
/// Keep any additional training data in [`Self::Candidate`]. For example, a continuous policy can retain the sample before a bounded transform. Use the transformed [`Self::Action`] both in simulation and in the real environment.
pub trait Proposal<S> {
    type Action;
    type Candidate: Copy;
    type Parameters;
    type Error;

    /// Append one prediction per state in input order to an empty buffer. Rows must be independent of batch size and order.
    fn predict(
        &mut self,
        states: &[&S],
        out: &mut Vec<Prediction<Self::Parameters>>,
    ) -> Result<(), Self::Error>;

    /// Root predictions for [`SampledPlanner`]. The planner only uses policy parameters here. When value and policy are expensive separate computations, return the same parameters with a finite placeholder such as zero. [`Candidates`] and [`Enumerated`] need both fields at the root and always call [`Self::predict`].
    fn predict_root(
        &mut self,
        states: &[&S],
        out: &mut Vec<Prediction<Self::Parameters>>,
    ) -> Result<(), Self::Error> {
        self.predict(states, out)
    }

    /// Use only the supplied random stream for a fresh draw. The zero-based slot can also index a ranked list or reserve the first action for a fixed controller.
    fn draw(
        &self,
        state: &S,
        policy: &Self::Parameters,
        slot: usize,
        rng: &mut Rng,
    ) -> Result<Self::Candidate, Self::Error>;

    /// Optional log of target prior divided by proposal density or mass. Used only by [`Candidates`], which samples its entire support before allocation. For draws from the prior the ratio is one and each slot has the same weight. Use negative infinity for zero target mass.
    fn log_weight(
        &self,
        _state: &S,
        _policy: &Self::Parameters,
        _candidate: Self::Candidate,
    ) -> f64 {
        0.
    }

    /// The physical action represented by a candidate.
    fn action(&self, candidate: Self::Candidate) -> Self::Action;
}

// Roots borrow the observation for the call. Only simulated states belong to the tree.
enum State<'s, S> {
    Root(&'s S),
    Child(S),
}

impl<S> State<'_, S> {
    fn get(&self) -> &S {
        match self {
            Self::Root(s) => s,
            Self::Child(s) => s,
        }
    }
}

// Use one projection type for both fixed and sampled menus.
pub(super) fn physical_action<S, M: Proposal<S>>(model: &M) -> impl Fn(&M::Candidate) -> M::Action {
    move |candidate| model.action(*candidate)
}

/// A simple generator from a sampling function and a scalar value estimate.
#[derive(Clone, Copy, Debug)]
pub struct Generator<P, V> {
    draw: P,
    value: V,
}

impl<P, V> Generator<P, V> {
    pub fn new<S, A: Copy>(draw: P, value: V) -> Self
    where
        P: Fn(&S, &mut Rng) -> A,
        V: Fn(&S) -> f64,
    {
        Self { draw, value }
    }
}

impl<S, A: Copy, P: Fn(&S, &mut Rng) -> A, V: Fn(&S) -> f64> Proposal<S> for Generator<P, V> {
    type Action = A;
    type Candidate = A;
    type Parameters = ();
    type Error = Infallible;

    fn predict(&mut self, states: &[&S], out: &mut Vec<Prediction<()>>) -> Result<(), Infallible> {
        out.extend(states.iter().map(|state| Prediction {
            policy: (),
            value: (self.value)(state),
        }));
        Ok(())
    }

    fn predict_root(
        &mut self,
        states: &[&S],
        out: &mut Vec<Prediction<()>>,
    ) -> Result<(), Infallible> {
        out.resize(
            states.len(),
            Prediction {
                policy: (),
                value: 0.,
            },
        );
        Ok(())
    }

    fn draw(&self, state: &S, _: &(), _: usize, rng: &mut Rng) -> Result<A, Infallible> {
        Ok((self.draw)(state, rng))
    }

    fn action(&self, candidate: A) -> A {
        candidate
    }
}

/// The simulator and the proposal keep their original error types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error<D, P> {
    Dynamics(D),
    Proposal(P),
    Count { expected: usize, received: usize },
    Search(sampled::Error),
    Target(root::Error),
    InvalidLambda,
    InvalidWeight,
}

impl<D, P> From<sampled::Error> for Error<D, P> {
    fn from(value: sampled::Error) -> Self {
        Self::Search(value)
    }
}

impl<D: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for Error<D, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dynamics(d) => write!(f, "simulation failed ({d:?})"),
            Self::Proposal(p) => write!(f, "proposal failed ({p:?})"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} predictions, received {received}")
            }
            Self::Search(e) => e.fmt(f),
            Self::Target(e) => e.fmt(f),
            Self::InvalidWeight => f.write_str("invalid proposal weights or zero total mass"),
            Self::InvalidLambda => f.write_str("lambda must be in [0, 1]"),
        }
    }
}
impl<D: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for Error<D, P> {}

/// Search a fully observed task without listing actions or assigning IDs to states. Independent root slots can share one prediction batch. Adaptive searches submit one request per live tree in each batch. Use [`crate::rl::reanalyze`] to search stored observations.
///
/// ```
/// use arbolearn::rl::{Policy, Step, planning::{Generator, SampledPlanner}};
/// use arbolearn::rng::Rng;
/// use arbolearn::sampled::Widening;
///
/// let controls = Generator::new(|_: &f64, rng| rng.open01(), |_| 0.);
/// let step = |target: &f64, action: &f64, _: &mut Rng| {
///     Ok::<_, ()>(Step::terminal(*target, 1. - (target - action).abs()))
/// };
/// let mut actor = SampledPlanner::new(step, controls, 64);
/// actor.config.outcomes = Widening::ONE;
/// let decision = actor.act(&0.7, &mut Rng::new(1))?;
/// assert_eq!(decision.info.policy.len(), 8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SampledPlanner<T, M> {
    /// Same inputs and return type as the step function of [`crate::rl::Simulator`].
    pub step: T,
    pub model: M,
    /// Includes [`sampled::RootSchedule`]. With 32 fixed slots and 128 simulations, four rounds give every slot four visits. Two rounds leave the other 64 visits to UCT. Set `config.outcomes` to [`sampled::Widening::Always`] for a fresh sample on each visit.
    pub config: TreeConfig,
    /// Maximum rows per model call and live trees per group. By default group all roots together. If each visit opens a new slot, live successors also share batches, regardless of the depth limit. When outcomes can be cached, the default successor limit is the larger of the root count and visits per root. An explicit limit replaces this default.
    pub batch_limit: Option<std::num::NonZeroUsize>,
    /// Multiply this by each simulated step's task discount.
    pub gamma: f64,
    /// Weight of the search continuation beyond each new decision.
    pub lambda: f64,
    /// Training distribution over proposed slots.
    pub target: Target,
    /// [`Play::Recommended`] plays the most visited candidate, or the highest surviving mean under [`Self::halving`]. [`Play::Improved`] draws from the training distribution.
    pub play: Play,
}

type Plans<A, C, D, P> = Result<crate::rl::PricedDecisions<A, TrainingTargets<C>>, Error<D, P>>;
type SearchResult<A, D, P> = Result<Vec<Outcome<A>>, Error<D, P>>;

impl<T, M> SampledPlanner<T, M> {
    /// Use square-root widening on actions and outcomes. Set `config.outcomes = Widening::ONE` to store one exact transition per action for deterministic dynamics.
    pub fn new<S, D>(step: T, model: M, simulations: u32) -> Self
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        Self {
            step,
            model,
            batch_limit: None,
            config: TreeConfig {
                simulations,
                ..Default::default()
            },
            gamma: 1.,
            lambda: 1.,
            target: Target::Improved,
            play: Play::Recommended,
        }
    }

    /// Select a teaching distribution without changing widening or UCT.
    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Apply a rule to all sampled slots.
    #[must_use]
    pub fn with_rule(self, rule: impl Into<crate::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    /// Bound the number of predictions per model call, including generated successors. Zero means one. Use row-independent predictions and the supplied random streams so splitting a batch preserves its results.
    #[must_use]
    pub fn with_batch_limit(mut self, limit: usize) -> Self {
        self.batch_limit = std::num::NonZeroUsize::new(limit.max(1));
        self
    }

    fn limit(&self) -> usize {
        self.batch_limit
            .map_or(usize::MAX, std::num::NonZeroUsize::get)
    }

    /// Evaluate one fresh action on each visit. This is a one-level sampled tree. The default plays and teaches a greedy choice with uniform ties. Set `rule` to use another distribution. By default, all live successor predictions in the batch share a single call.
    ///
    /// For stochastic dynamics this gives one sampled return per slot. Use [`Self::repeated_sweep`] to evaluate every slot several times, [`Self::pooled_by`] for repeated draws of the same action, or [`Self::new`] for adaptive allocation.
    pub fn sweep<S, D>(step: T, model: M, slots: u32) -> Self
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let mut planner = Self::new(step, model, slots);
        planner.config.actions = sampled::Widening::Always;
        planner.config.max_depth = 1;
        planner.target = Rule::GREEDY.into();
        planner.play = Play::Improved;
        planner
    }
}

fn check_step<S>(step: &Step<S>) -> Result<(), sampled::Error> {
    step.raw_edge().check_edge(
        sampled::Error::InvalidDiscount,
        sampled::Error::InvalidUtility,
    )
}

// A truncation is the final bootstrap. Only a new decision can mix in deeper returns.
fn predicted_edge<S>(
    step: &Step<S>,
    gamma: f64,
    trace: Lambda,
    value: f64,
) -> crate::utility::Backup<f64> {
    let edge = step.backup(gamma);
    if step.end == End::Continuing {
        trace.edge(edge, value)
    } else {
        edge
    }
}

fn predict<S, M: Proposal<S>, D>(
    model: &mut M,
    states: &[&S],
    outputs: &mut Vec<Prediction<M::Parameters>>,
) -> Result<(), Error<D, M::Error>> {
    model.predict(states, outputs).map_err(Error::Proposal)?;
    check_batch(states.len(), outputs)
}

fn check_batch<D, P, Params>(
    expected: usize,
    outputs: &[Prediction<Params>],
) -> Result<(), Error<D, P>> {
    if outputs.len() != expected {
        return Err(Error::Count {
            expected,
            received: outputs.len(),
        });
    }
    if outputs.iter().any(|x| !x.value.is_finite()) {
        return Err(sampled::Error::InvalidUtility.into());
    }
    Ok(())
}
