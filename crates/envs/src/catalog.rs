//! Choose a task at run time, then check its spaces once before using a typed learner.

use crate::{
    Acrobot, CartPole, CliffWalking, Error, FrozenLake, MountainCar, MountainCarContinuous,
    Pendulum, Space, Spec, Task,
};
use arbolearn::rl::{Discrete, Env, Step};
use arbolearn::rng::Rng;
use std::marker::PhantomData;

/// A zero-based index or a real vector. Encoded states and actions have the same two forms.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Index(usize),
    Vector(Vec<f32>),
}

impl Space {
    pub fn contains(&self, value: &Value) -> bool {
        match value {
            Value::Index(i) => self.contains_index(*i),
            Value::Vector(v) => self.contains_vector(v),
        }
    }
}

/// A task observation with an ordered legal mask. Continuous controls have an empty list.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub state: Value,
    pub actions: Vec<usize>,
}

impl Frame {
    /// Validate ranges, action uniqueness, and terminal conventions.
    pub fn valid(&self, spec: &Spec, terminal: bool) -> bool {
        spec.observation.contains(&self.state)
            && match spec.action {
                Space::Discrete(n) if !terminal => {
                    !self.actions.is_empty()
                        && self.actions.len() <= n
                        && self.actions.iter().all(|&i| i < n)
                        && if self.actions.len() <= 16 {
                            self.actions
                                .iter()
                                .enumerate()
                                .all(|(i, a)| self.actions.iter().take(i).all(|b| a != b))
                        } else {
                            let mut seen =
                                std::collections::HashSet::with_capacity(self.actions.len());
                            self.actions.iter().all(|i| seen.insert(i))
                        }
                }
                _ => self.actions.is_empty(),
            }
    }
}

/// A Rust representation of a single space.
pub trait Element: Sized {
    fn accepts(space: &Space) -> bool;
    fn into_value(self) -> Value;
    fn from_value(value: Value) -> Option<Self>;
}

impl Element for usize {
    fn accepts(space: &Space) -> bool {
        matches!(space, Space::Discrete(_))
    }
    fn into_value(self) -> Value {
        Value::Index(self)
    }
    fn from_value(value: Value) -> Option<Self> {
        match value {
            Value::Index(i) => Some(i),
            _ => None,
        }
    }
}

impl<const N: usize> Element for [f32; N] {
    fn accepts(space: &Space) -> bool {
        matches!(space, Space::Box(b) if b.len() == N)
    }
    fn into_value(self) -> Value {
        Value::Vector(self.into())
    }
    fn from_value(value: Value) -> Option<Self> {
        Vec::from_value(value)?.try_into().ok()
    }
}

impl Element for Vec<f32> {
    fn accepts(space: &Space) -> bool {
        matches!(space, Space::Box(_))
    }
    fn into_value(self) -> Value {
        Value::Vector(self)
    }
    fn from_value(value: Value) -> Option<Self> {
        match value {
            Value::Vector(v) => Some(v),
            _ => None,
        }
    }
}

/// Use [`Discrete`] for a task with numeric slots. Use the state itself for continuous control.
pub trait Observation: Sized {
    fn compatible(spec: &Spec) -> bool;
    fn into_frame(self) -> Frame;
    fn from_frame(frame: Frame) -> Option<Self>;
}

impl<S: Element> Observation for Discrete<S, usize> {
    fn compatible(spec: &Spec) -> bool {
        S::accepts(&spec.observation) && matches!(spec.action, Space::Discrete(_))
    }
    fn into_frame(self) -> Frame {
        Frame {
            state: self.state.into_value(),
            actions: self.actions,
        }
    }
    fn from_frame(frame: Frame) -> Option<Self> {
        Some(Discrete::new(S::from_value(frame.state)?, frame.actions))
    }
}

impl<S: Element> Observation for S {
    fn compatible(spec: &Spec) -> bool {
        S::accepts(&spec.observation) && matches!(spec.action, Space::Box(_))
    }
    fn into_frame(self) -> Frame {
        Frame {
            state: self.into_value(),
            actions: Vec::new(),
        }
    }
    fn from_frame(frame: Frame) -> Option<Self> {
        if !frame.actions.is_empty() {
            return None;
        }
        S::from_value(frame.state)
    }
}

type Dynamic = dyn Task<Observation = Frame, Action = Value, Reward = f64, Error = Error> + Send;

/// A task selected dynamically by [`make`]. [`Task::typed`] connects it to a Rust policy.
pub struct Environment(Box<Dynamic>);

impl Env for Environment {
    type Observation = Frame;
    type Action = Value;
    type Reward = f64;
    type Error = Error;

    fn step_reward_sum(&self) -> Option<arbolearn::utility::Continuation<f64>> {
        self.0.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Frame, Error> {
        self.0.reset(rng)
    }
    fn step(&mut self, action: &Value, rng: &mut Rng) -> Result<Step<Frame>, Error> {
        self.0.step(action, rng)
    }
}
impl Task for Environment {
    fn spec(&self) -> Spec {
        self.0.spec()
    }
}

/// Convert a typed task to the common representation. Use this for a user-defined worker.
pub struct Erased<T>(pub T);

impl<T: Task<Observation: Observation, Action: Element>> Env for Erased<T>
where
    T::Error: From<Error>,
{
    type Observation = Frame;
    type Action = Value;
    type Reward = f64;
    type Error = T::Error;
    fn step_reward_sum(&self) -> Option<arbolearn::utility::Continuation<f64>> {
        self.0.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Frame, T::Error> {
        Ok(self.0.reset(rng)?.into_frame())
    }
    fn step(&mut self, action: &Value, rng: &mut Rng) -> Result<Step<Frame>, T::Error> {
        let a = T::Action::from_value(action.clone()).ok_or(Error::InvalidAction)?;
        Ok(self
            .0
            .step(&a, rng)?
            .map_observation(Observation::into_frame))
    }
}

impl<T: Task<Observation: Observation, Action: Element>> Task for Erased<T>
where
    T::Error: From<Error>,
{
    fn spec(&self) -> Spec {
        self.0.spec()
    }
}

/// A dynamic environment after checking its spaces against a policy's Rust types.
pub struct Typed<T, O, A> {
    task: T,
    types: PhantomData<fn(A) -> O>,
}

impl<T: Task, O: Observation, A: Element> Typed<T, O, A> {
    pub(crate) fn new(task: T) -> Result<Self, Error> {
        let spec = task.spec();
        if !spec.valid() || !O::compatible(&spec) || !A::accepts(&spec.action) {
            return Err(Error::IncompatibleSpace);
        }
        Ok(Self {
            task,
            types: PhantomData,
        })
    }

    pub fn into_inner(self) -> T {
        self.task
    }
}

impl<T: Task<Observation = Frame, Action = Value>, O: Observation, A: Element + Clone> Env
    for Typed<T, O, A>
where
    T::Error: From<Error>,
{
    type Observation = O;
    type Action = A;
    type Reward = f64;
    type Error = T::Error;
    fn step_reward_sum(&self) -> Option<arbolearn::utility::Continuation<f64>> {
        self.task.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<O, T::Error> {
        O::from_frame(self.task.reset(rng)?).ok_or_else(|| Error::IncompatibleSpace.into())
    }
    fn step(&mut self, a: &A, rng: &mut Rng) -> Result<Step<O>, T::Error> {
        let Step {
            observation,
            reward,
            end,
            discount,
        } = self.task.step(&a.clone().into_value(), rng)?;
        Ok(Step {
            observation: O::from_frame(observation).ok_or(Error::IncompatibleSpace)?,
            reward,
            end,
            discount,
        })
    }
}

impl<T: Task<Observation = Frame, Action = Value>, O: Observation, A: Element + Clone> Task
    for Typed<T, O, A>
where
    T::Error: From<Error>,
{
    fn spec(&self) -> Spec {
        self.task.spec()
    }
}

macro_rules! catalog {
    ($($id:literal => $task:expr),* $(,)?) => {
        /// Identifiers recognized by [`make`].
        pub const IDS: &[&str] = &[$($id),*];

        /// Construct a native task with its standard parameters.
        pub fn make(id: &str) -> Result<Environment, Error> {
            let task: Box<Dynamic> = match id {
                $($id => Box::new(Erased($task)),)*
                _ => return Err(Error::UnknownTask),
            };
            Ok(Environment(task))
        }
    }
}

catalog! {
    "FrozenLake-v1" => FrozenLake::default(),
    "FrozenLake8x8-v1" => FrozenLake::large(),
    "CliffWalking-v1" => CliffWalking::default(),
    "CartPole-v1" => CartPole::default(),
    "MountainCar-v0" => MountainCar::default(),
    "MountainCarContinuous-v0" => MountainCarContinuous::default(),
    "Pendulum-v1" => Pendulum::default(),
    "Acrobot-v1" => Acrobot::default(),
}
