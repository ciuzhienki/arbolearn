//! Standard environments for [`arbolearn::rl`]. Raw dynamics use [`Env`]. Use [`Task::runner`] to apply the benchmark time limit and keep the true final observation at truncation.
//!
//! ```
//! use arbolearn::rl::control::{EpsilonGreedy, QTable};
//! use arbolearn_envs::{FrozenLake, Task};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut env = FrozenLake::dry().runner(12);
//! let mut table = QTable::default();
//! for _ in 0..10_000 {
//!     let row = env.step(&mut table.policy(EpsilonGreedy::new(0.2)?))?;
//!     table.q_learning(&row, 0.2, 0.97)?;
//! }
//! # Ok(())
//! # }
//! ```

use arbolearn::rl::{Discrete, Env, Runner, Step};
use std::num::NonZeroUsize;

pub mod catalog;
pub mod remote;
pub use catalog::{Environment, Frame, IDS, Typed, Value, make};
mod classic;
mod grid;
pub use classic::{Acrobot, CartPole, MountainCar, MountainCarContinuous, Pendulum};
pub use grid::{CliffWalking, FrozenLake};

/// Zero-based indices or a vector of real coordinates with inclusive bounds.
/// An infinite endpoint permits all finite values on that side.
#[derive(Clone, Debug, PartialEq)]
pub enum Space {
    Discrete(usize),
    Box(Vec<[f32; 2]>),
}

impl Space {
    pub fn valid(&self) -> bool {
        match self {
            Self::Discrete(n) => *n != 0,
            Self::Box(bounds) => {
                !bounds.is_empty()
                    && bounds
                        .iter()
                        .all(|&[a, b]| a <= b && a < f32::INFINITY && b > f32::NEG_INFINITY)
            }
        }
    }

    pub fn contains_index(&self, index: usize) -> bool {
        matches!(self, Self::Discrete(n) if index < *n)
    }

    pub fn contains_vector(&self, point: &[f32]) -> bool {
        matches!(self, Self::Box(bounds) if bounds.len() == point.len() &&
            bounds.iter().zip(point).all(|(&[a,b], &x)| x.is_finite() && (a..=b).contains(&x)))
    }
}

/// Description used for inspection and checking a remote worker before sending actions.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub id: String,
    pub observation: Space,
    pub action: Space,
    pub max_steps: Option<NonZeroUsize>,
}

impl Spec {
    fn new(id: &str, observation: Space, action: Space, max_steps: usize) -> Self {
        Self {
            id: id.to_owned(),
            observation,
            action,
            max_steps: NonZeroUsize::new(max_steps),
        }
    }

    pub fn valid(&self) -> bool {
        !self.id.is_empty() && self.observation.valid() && self.action.valid()
    }
}

/// A task with a declared space and an optional evaluation time limit.
pub trait Task: Env<Reward = f64> {
    fn spec(&self) -> Spec;

    /// Check the types once for a task selected at runtime, for example
    /// `make("CartPole-v1")?.typed::<Discrete<[f32; 4], usize>, usize>()?`.
    fn typed<O: catalog::Observation, A: catalog::Element + Clone>(
        self,
    ) -> Result<Typed<Self, O, A>, Error>
    where
        Self: Sized + Task<Observation = Frame, Action = Value>,
        Self::Error: From<Error>,
    {
        Typed::new(self)
    }

    fn runner(self, seed: u64) -> Runner<Self>
    where
        Self: Sized,
    {
        let limit = self.spec().max_steps;
        let runner = Runner::new(self, seed);
        match limit {
            Some(limit) => runner.with_time_limit(limit),
            None => runner,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NeedsReset,
    InvalidAction,
    InvalidState,
    InvalidMap,
    InvalidProbability,
    UnknownTask,
    IncompatibleSpace,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NeedsReset => "reset the environment before the next action",
            Self::InvalidAction => "action outside the declared space",
            Self::InvalidState => "invalid simulation state",
            Self::InvalidMap => "expected a rectangular lake with one start and at least one goal",
            Self::InvalidProbability => "expected a probability in [0, 1]",
            Self::IncompatibleSpace => "types do not match the task spaces",
            Self::UnknownTask => "unknown environment identifier",
        })
    }
}

impl std::error::Error for Error {}

fn view<S>(state: S, choices: usize) -> Discrete<S, usize> {
    Discrete::new(state, (0..choices).collect::<Vec<_>>())
}

fn discrete_step<S>(
    state: S,
    choices: usize,
    reward: f64,
    terminal: bool,
) -> Step<Discrete<S, usize>> {
    if terminal {
        Step::terminal(Discrete::new(state, []), reward)
    } else {
        Step::new(view(state, choices), reward)
    }
}

fn force(value: f32, bound: f32) -> Result<f64, Error> {
    if (-bound..=bound).contains(&value) {
        Ok(f64::from(value))
    } else {
        Err(Error::InvalidAction)
    }
}
