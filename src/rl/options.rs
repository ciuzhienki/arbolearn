//! Temporally extended actions on the same menu as primitive actions.
//!
//! Use [`Sequences`] for open-loop plans or [`PolicyOption`] for an existing batch policy, including another planner. [`Combined`] puts them on the same menu as learned [`Skills`]. [`Options`] executes a choice against primitive dynamics or wraps a real environment. The outer learner, model, or search applies the same per-primitive `gamma` once to the resulting step.
//! Use [`Projected`] to share skills across local state and action conventions while the outer planner keeps the full observation.
//!
//! The controller always sees primitive observations. Keep option IDs distinct from every primitive ID. With `usize` slots, allocate enough space in the policy head for both sets and keep the mapping fixed for the life of replay.
//!
//! At the subnormal boundary each primitive's effective discount rounds as in [`Step::backup`], including a value that rounds to zero. Ordinary factors accumulate in path order, so regrouping can change rounding.
//! A product of several live discounts can still weight a large later reward inside the option. The final [`Step::discount`] itself is rounded to a single `f64`.
//!
//! ```
//! use arbolearn::rl::{Discrete, Step, options::{Input, Options, Sequences}};
//! use std::num::NonZeroUsize;
//!
//! let mut plans = Sequences::default();
//! plans.insert(2, [0, 1])?;
//! let mut options = Options::new(plans, 0.5, NonZeroUsize::new(8).unwrap())?;
//! let start = Discrete::new(0, [0, 1]);
//! assert_eq!(options.menu(start.clone())?.actions, [0, 1, 2]);
//! let result = options.run(Input::new(start, 2, 17), |s, a| {
//!     Ok::<_, ()>(Step::new(Discrete::new(s.state + 1, [0, 1]), 2. + f64::from(*a)))
//! })?;
//! assert_eq!(result.info.duration.get(), 2);
//! assert_eq!(result.info.reward_sum, 5.);
//! assert_eq!(result.next.backup(0.5).apply(4.), 2. + 0.5 * (3. + 0.5 * 4.));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use super::{Discrete, End, Step, returns};
use crate::utility::{Continuation, Prefix, Utility};
use std::num::NonZeroUsize;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

mod _combined;
mod _controller;
mod _execute;
mod _projected;
mod _skills;
pub use _combined::{Combined, CombinedError, OptionIds};
pub use _controller::{PolicyOption, Sequences};
pub use _execute::OptionEnv;
pub use _projected::Projected;
pub use _skills::{Demonstration, Skill, Skills};
#[cfg(test)]
mod _skill_tests;
#[cfg(test)]
mod _tests;

// Defer the last task discount until we know whether the caller or another primitive will supply its gamma. This also works when gamma is zero.
pub(super) struct Segment<R> {
    path: Prefix<R>,
    pub(super) raw: Continuation<R>,
    gamma: f64,
    last: f64,
    steps: usize,
}

impl<R: Utility> Segment<R> {
    pub(super) fn new(gamma: f64) -> Self {
        Self {
            path: Prefix::new(),
            raw: Continuation::new(R::zero()),
            gamma,
            last: 1.,
            steps: 0,
        }
    }

    pub(super) fn push<O>(
        &mut self,
        row: &Step<O, R>,
        score: Continuation<R>,
    ) -> Result<(), returns::Error> {
        row.raw_edge()
            .check_edge(returns::Error::InvalidDiscount, returns::Error::NonFinite)?;
        if self.steps > 0 {
            let effective = self.last * self.gamma;
            if effective < f64::MIN_POSITIVE {
                // Match the individual Step::backup at the subnormal boundary.
                self.path.discount_by(effective);
            } else {
                // Keep the original left-to-right rounding on ordinary paths.
                self.path.discount_by(self.last);
                self.path.discount_by(self.gamma);
            }
        }
        self.path.add_reward(row.reward);
        self.last = row.continuation();
        returns::finite(self.path.edge().reward)?;
        self.raw = self.raw.plus(score);
        returns::finite(self.raw.value())?;
        self.steps += 1;
        Ok(())
    }

    pub(super) fn finish<O>(mut self, observation: O, end: End) -> Step<O, R> {
        self.path.discount_by(self.last);
        let edge = self.path.edge();
        Step {
            observation,
            end,
            reward: edge.reward,
            discount: edge.discount,
        }
    }
}

/// A choice at a decision boundary. Supply the primitive observation before adding options to the menu. The seed controls only the option.
#[derive(Clone, Debug)]
pub struct Input<S, A = usize> {
    pub observation: Discrete<S, A>,
    pub action: A,
    pub seed: u64,
    /// Remaining primitive steps before an external truncation, if any.
    remaining: Option<NonZeroUsize>,
    limit: NonZeroUsize,
}

impl<S, A> Input<S, A> {
    pub fn new(observation: Discrete<S, A>, action: A, seed: u64) -> Self {
        Self {
            observation,
            action,
            seed,
            remaining: None,
            limit: NonZeroUsize::MAX,
        }
    }

    fn duration_limit(&self, global: NonZeroUsize, primitive: bool) -> NonZeroUsize {
        if primitive {
            NonZeroUsize::MIN
        } else {
            global
                .min(self.limit)
                .min(self.remaining.unwrap_or(NonZeroUsize::MAX))
        }
    }

    /// Ask the outer policy to decide again after at most this many primitive steps. The smaller of this limit and the one in [`Options::new`] applies. Reaching it returns [`Stop::Limit`] on a continuing option. An episode boundary or a pending interruption takes precedence.
    ///
    /// Use [`Self::with_remaining`] for an episode deadline. When caching model predictions, determine this limit from the state and action.
    #[must_use]
    pub fn with_limit(mut self, steps: NonZeroUsize) -> Self {
        self.limit = steps;
        self
    }

    /// Bound primitive time independently for each lane. Reaching this horizon ends the episode with a bootstrap. A natural termination still takes precedence. The option's own limit only returns control.
    #[must_use]
    pub fn with_remaining(mut self, steps: NonZeroUsize) -> Self {
        self.remaining = Some(steps);
        self
    }
}

/// One active option about to choose its next primitive. Lane numbers are stable while shorter options drop out of the batch.
#[derive(Debug)]
pub struct Call<'a, S, A = usize> {
    pub observation: &'a Discrete<S, A>,
    pub option: &'a A,
    pub lane: usize,
    /// Primitive steps already executed in this option.
    pub elapsed: usize,
    /// A fresh policy seed for this option and elapsed time.
    pub seed: u64,
}

// Copying a request for a controller sub-batch only copies references.
impl<S, A> Copy for Call<'_, S, A> {}
impl<S, A> Clone for Call<'_, S, A> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Return control to the outer policy after at least one real step. Neither kind of return ends the episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command<A> {
    Act(A),
    Finish,
    Interrupt,
}

/// Initiation, internal policy, and termination for a set of options.
pub trait Controller<S, A = usize> {
    type Error;

    /// Hard upper bound on primitive commands for one invocation, before external limits. The default leaves the duration to the executor. Return `None` to decline a quote, for example for an unknown program ID.
    ///
    /// [`Options::work_bound`] trusts this promise for every possible continuation, including retries. Do not use a mean or a demonstration length. Quoting must leave the controller unchanged. Execution never consults this hint.
    fn duration_bound(&self, _: &Discrete<S, A>, _: &A) -> Option<NonZeroUsize> {
        Some(NonZeroUsize::MAX)
    }

    /// Append the distinct option IDs available here, in policy order. The observation has the original primitive menu. The same input should always produce the same set while planning or collecting.
    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>);

    /// Append one decision per live option, in order. Test an external interruption before requesting the next primitive. A controller that loses its legal continuation can finish after a nonempty prefix.
    ///
    /// # Errors
    ///
    /// Return the controller's error to abort the affected batch.
    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error>;
}

/// One primitive dynamics request. `lane` indexes the original batch.
#[derive(Debug)]
pub struct Request<'a, S, A = usize> {
    pub lane: usize,
    pub observation: &'a Discrete<S, A>,
    pub action: &'a A,
}

/// What returned control to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The caller chose a primitive directly.
    Primitive,
    /// The controller finished the option.
    Finished,
    /// The controller obeyed an external interruption.
    Interrupted,
    /// The per-decision limit was reached before consulting the controller again.
    Limit,
    /// The environment terminated or truncated. See the step's [`End`].
    Boundary,
}

/// Metadata of one completed decision. Store this alongside a replay row when evaluation also needs the undiscounted task score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Info<R = f64> {
    pub duration: NonZeroUsize,
    pub reward_sum: R,
    pub stop: Stop,
}

/// A collapsed edge with the actual final primitive observation. Add the next menu with [`Options::menu`] if a policy will act on this successor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome<O, R = f64> {
    pub next: Step<O, R>,
    pub info: Info<R>,
}

/// Cumulative counts, including work already submitted on failed batches. The controller may do less inference than the number of queries, for example when its termination test finishes an option without calling a policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub decisions: u64,
    pub environment_steps: u64,
    pub controller_queries: u64,
    pub controller_batches: u64,
    pub dynamics_batches: u64,
}

/// A malformed option menu or program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Invalid {
    /// Repeated option ID or alias of a primitive.
    Collision,
    /// An option cannot yield a zero-length transition.
    Empty,
    /// Program expansion exceeds the addressable range.
    Length,
    /// A trajectory is empty, crosses a credit or episode boundary, has a gap, or contains an unavailable action.
    Path,
    /// A skill is absent or cannot follow another with the given state keys.
    Incompatible,
    /// Invalid scores or trajectory values.
    Return(returns::Error),
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Collision => "option IDs must be distinct from primitives and other options",
            Self::Empty => "an option must execute at least one primitive",
            Self::Length => "option sequence is too long",
            Self::Path => "expected a contiguous path of legal actions ending at or before the first zero effective discount",
            Self::Incompatible => "missing or incompatible skill",
            Self::Return(error) => return error.fmt(f),
        })
    }
}

impl std::error::Error for Invalid {}

/// A failed option can already have moved the environment. Reset all affected real lanes before retrying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error<D, C> {
    Dynamics(D),
    Controller(C),
    Menu(Invalid),
    Return(returns::Error),
    /// A controller or dynamics batch returned the wrong number of rows.
    Count,
    /// Reset before stepping the environment.
    NeedsReset,
    /// An external interruption was already pending before starting.
    Cancelled,
    /// A selected option or requested primitive is unavailable.
    Unavailable {
        lane: usize,
    },
    /// The controller returned without taking a step.
    Empty {
        lane: usize,
    },
}

impl<D: std::fmt::Debug, C: std::fmt::Debug> std::fmt::Display for Error<D, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dynamics(e) => write!(f, "option dynamics failed ({e:?})"),
            Self::Controller(e) => write!(f, "option controller failed ({e:?})"),
            Self::Menu(e) => e.fmt(f),
            Self::Return(e) => e.fmt(f),
            Self::Count => f.write_str("wrong option batch length"),
            Self::NeedsReset => f.write_str("reset before executing an option"),
            Self::Cancelled => f.write_str("option cancelled before its first step"),
            Self::Unavailable { lane } => write!(f, "unavailable action in lane {lane}"),
            Self::Empty { lane } => write!(f, "empty option in lane {lane}"),
        }
    }
}
impl<D: std::fmt::Debug, C: std::fmt::Debug> std::error::Error for Error<D, C> {}

/// A per-primitive discount and a hard bound on environment steps for one invocation. The bound does not truncate the episode.
#[derive(Clone, Debug)]
pub struct Options<C> {
    pub controller: C,
    gamma: f64,
    limit: NonZeroUsize,
    work: Work,
    interrupt: Option<Arc<AtomicBool>>,
    // A positive depth marks an already dispatched step of the parent.
    depth: u64,
}

impl<C> Options<C> {
    /// # Errors
    ///
    /// The per-primitive gamma must be finite and in `[0,1]`.
    pub fn new(controller: C, gamma: f64, limit: NonZeroUsize) -> Result<Self, returns::Error> {
        returns::discount(gamma)?;
        Ok(Self {
            controller,
            gamma,
            limit,
            work: Work::default(),
            interrupt: None,
            depth: 0,
        })
    }

    /// Set a signal for an independent decision. Check it at entry, after each controller batch, and after each primitive dynamics batch. A pending request rejects a new option before any lane moves. Primitive choices remain available. Clones share the flag. The caller clears it before resuming.
    ///
    /// A request during inference stops further actions on a nonempty prefix with [`Stop::Interrupted`]. An admitted option still takes its first step. Episode boundaries and explicit controller finishes keep their own stop reasons. Controller failures, malformed replies, and invalid actions still return errors.
    #[must_use]
    pub fn with_interrupt(mut self, signal: Arc<AtomicBool>) -> Self {
        self.depth = 0;
        self.interrupt = Some(signal);
        self
    }

    /// Build an inner executor for calls already admitted by this one.
    ///
    /// The child inherits the current discount and interruption signal. Set the signal on the parent first. If it arrives between dispatch and the child's entry, the child still takes its mandatory first step.
    /// Its own limit and work counters count calls to the next level.
    ///
    /// Each nesting level derives a separate option stream. Even with the same seed, the child no longer reuses the parent's random draw to decide its first action. This changes seeded replays of nested stochastic controllers that previously shared the root stream.
    /// Independent decisions at the same level still need distinct seeds.
    ///
    /// Use this child only for steps dispatched by its parent. To make an independent decision, use [`Self::new`] and [`Self::with_interrupt`] so a pending signal can cancel the decision before any movement.
    #[must_use]
    pub fn nested<D>(&self, controller: D, limit: NonZeroUsize) -> Options<D> {
        Options {
            controller,
            gamma: self.gamma,
            limit,
            work: Work::default(),
            interrupt: self.interrupt.clone(),
            depth: self.depth.saturating_add(1),
        }
    }

    fn interrupted(&self) -> bool {
        self.interrupt
            .as_ref()
            .is_some_and(|s| s.load(Ordering::Relaxed))
    }

    pub fn work(&self) -> Work {
        self.work
    }

    /// Bound the additional [work](Work) of one [batch](Self::run_batch) before submitting it. Primitives take one dynamics request. Options run up to the shortest of the executor, invocation, episode, and [controller](Controller::duration_bound) limits. A fixed program that ends before the external limits can need one final controller query without a dynamics request.
    ///
    /// An empty batch costs nothing. An empty primitive menu, an unavailable fixed program, a count above `u64::MAX`, or a declined quote returns `None`. A quote does not guarantee admission or reserve resources.
    ///
    /// Keep the inputs, controller, and limits unchanged until execution. Price work inside callbacks separately.
    pub fn work_bound<S, A: Eq>(&self, inputs: &[Input<S, A>]) -> Option<Work>
    where
        C: Controller<S, A>,
    {
        let mut work = Work {
            decisions: u64::try_from(inputs.len()).ok()?,
            ..Work::default()
        };
        for input in inputs {
            if input.observation.actions.is_empty() {
                return None;
            }
            let primitive = input.observation.actions.contains(&input.action);
            let limit = input.duration_limit(self.limit, primitive).get();
            let mut steps = limit;
            if !primitive {
                let bound = self
                    .controller
                    .duration_bound(&input.observation, &input.action)?;
                steps = limit.min(bound.get());
                // The final query only fits below the limit, even at usize::MAX.
                let queries = u64::try_from(steps + usize::from(steps < limit)).ok()?;
                work.controller_queries = work.controller_queries.checked_add(queries)?;
                work.controller_batches = work.controller_batches.max(queries);
            }
            let steps = u64::try_from(steps).ok()?;
            work.environment_steps = work.environment_steps.checked_add(steps)?;
            work.dynamics_batches = work.dynamics_batches.max(steps);
        }
        Some(work)
    }

    /// Extend a primitive observation with all currently available options. Terminal observations have no available options.
    ///
    /// # Errors
    ///
    /// Rejects overlapping option and primitive IDs and duplicate options.
    pub fn menu<S, A: Eq>(&self, observation: Discrete<S, A>) -> Result<Discrete<S, A>, Invalid>
    where
        C: Controller<S, A>,
    {
        let mut ids = Vec::new();
        let offers = self.offers(&observation, &mut ids);
        append_options(observation, offers)
    }

    // A fresh query is required even if the menu was just displayed. Drain on every return path so failed admission cannot pollute a retry.
    fn offers<'a, S, A>(
        &self,
        observation: &Discrete<S, A>,
        ids: &'a mut Vec<A>,
    ) -> std::vec::Drain<'a, A>
    where
        C: Controller<S, A>,
    {
        if !observation.actions.is_empty() {
            self.controller.offer(observation, ids);
        }
        ids.drain(..)
    }
}

fn append_options<S, A: Eq>(
    mut observation: Discrete<S, A>,
    offers: impl ExactSizeIterator<Item = A>,
) -> Result<Discrete<S, A>, Invalid> {
    observation.actions.reserve(offers.len());
    for id in offers {
        if observation.actions.contains(&id) {
            return Err(Invalid::Collision);
        }
        observation.actions.push(id);
    }
    Ok(observation)
}
