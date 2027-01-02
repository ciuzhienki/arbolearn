//! Functional environments with an explicit state.

use super::{Env, Step};
use crate::rng::Rng;
use std::marker::PhantomData;

/// A simulator was used out of order or its reset or transition function failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulationError<E> {
    ResetRequired,
    Rejected(E),
}

impl<E: std::fmt::Debug> std::fmt::Display for SimulationError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ResetRequired => f.write_str("reset the simulator before stepping"),
            Self::Rejected(error) => write!(f, "simulation failed ({error:?})"),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for SimulationError<E> {}

/// An [`Env`] built from a reset function and a transition function. The current observation is the full simulation state.
///
/// Use the same model for simulated evaluation and planning, or use this adapter for a real task with simple dynamics. The transition is responsible for checking actions. It receives the environment random stream, separate from the policy's. To hide part of the state, apply [`EnvExt::map_observation`](super::EnvExt::map_observation).
///
/// ```
/// use arbolearn::rl::{Env, Simulator, Step};
/// use arbolearn::rng::Rng;
///
/// let mut sim = Simulator::new(
///     |_| Ok(0_u32),
///     |position, speed: &u32, _| {
///         let next = position.checked_add(*speed).ok_or("overflow")?;
///         Ok(if next >= 10 { Step::terminal(next, 1.0) } else { Step::new(next, 0.0) })
///     },
/// );
/// let mut rng = Rng::new(12);
/// assert_eq!(sim.reset(&mut rng)?, 0);
/// assert_eq!(sim.step(&3, &mut rng)?.observation, 3);
/// assert_eq!(sim.step(&7, &mut rng)?.reward, 1.0);
/// # Ok::<(), arbolearn::rl::SimulationError<&'static str>>(())
/// ```
pub struct Simulator<O, A, Init, Next> {
    current: Option<O>,
    init: Init,
    next: Next,
    action: PhantomData<fn(&A)>,
}

impl<O: Clone, A, Init, Next> Simulator<O, A, Init, Next> {
    /// Start closed. Call [`Env::reset`] before stepping and after an error or an episode boundary. A [`super::Runner`] handles these resets.
    pub fn new<R, E>(init: Init, next: Next) -> Self
    where
        Init: FnMut(&mut Rng) -> Result<O, E>,
        Next: FnMut(&O, &A, &mut Rng) -> Result<Step<O, R>, E>,
    {
        Self {
            current: None,
            init,
            next,
            action: PhantomData,
        }
    }
}

impl<O: Clone, A, R, E, Init, Next> Env for Simulator<O, A, Init, Next>
where
    Init: FnMut(&mut Rng) -> Result<O, E>,
    Next: FnMut(&O, &A, &mut Rng) -> Result<Step<O, R>, E>,
{
    type Observation = O;
    type Action = A;
    type Reward = R;
    type Error = SimulationError<E>;

    fn reset(&mut self, rng: &mut Rng) -> Result<O, Self::Error> {
        self.current = None;
        let observation = (self.init)(rng).map_err(SimulationError::Rejected)?;
        self.current = Some(observation.clone());
        Ok(observation)
    }

    fn step(&mut self, action: &A, rng: &mut Rng) -> Result<Step<O, R>, Self::Error> {
        let state = self.current.take().ok_or(SimulationError::ResetRequired)?;
        let next = (self.next)(&state, action, rng).map_err(SimulationError::Rejected)?;
        if !next.end.done() {
            self.current = Some(next.observation.clone());
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{Decision, End, Runner};

    #[test]
    fn reset_errors_and_all_boundaries_close_the_cursor() {
        let mut rng = Rng::new(71);
        let mut starts = [Ok(4), Err("missing"), Ok(5), Ok(6), Ok(7)].into_iter();
        let mut sim = Simulator::new(
            |_| starts.next().unwrap(),
            |&s, &a, _| match a {
                1 => Ok(Step::new(s + a, 1.0)),
                2 => Ok(Step::terminal(s + a, 4.0)),
                3 => Ok(Step {
                    end: End::Truncated,
                    ..Step::new(s + a, 2.0)
                }),
                _ => Err("bad action"),
            },
        );
        let closed = Err(SimulationError::ResetRequired);
        assert_eq!(sim.step(&1, &mut rng), closed);
        assert_eq!(sim.reset(&mut rng), Ok(4));
        assert_eq!(
            sim.reset(&mut rng),
            Err(SimulationError::Rejected("missing"))
        );
        assert_eq!(sim.step(&1, &mut rng), closed);
        assert_eq!(sim.reset(&mut rng), Ok(5));
        assert_eq!(
            sim.step(&0, &mut rng),
            Err(SimulationError::Rejected("bad action"))
        );
        assert_eq!(sim.step(&1, &mut rng), closed);
        for (start, action) in [(6, 2), (7, 3)] {
            assert_eq!(sim.reset(&mut rng), Ok(start));
            assert_eq!(sim.step(&1, &mut rng).unwrap().observation, start + 1);
            let last = sim.step(&action, &mut rng).unwrap();
            assert_eq!(last.observation, start + 1 + action);
            assert!(last.end.done());
            assert_eq!(sim.step(&1, &mut rng), closed);
        }
    }

    #[test]
    fn simulator_randomness_is_independent_of_policy_draws() {
        let sample = |draws| {
            let sim = Simulator::new(
                |rng| Ok::<_, ()>(rng.next_u64()),
                |&s, _: &(), rng| Ok(Step::terminal(s, rng.open01())),
            );
            let mut runner = Runner::new(sim, 9);
            let mut rows = Vec::new();
            for _ in 0..8 {
                rows.push(
                    runner
                        .step(&mut |_: &u64, rng: &mut Rng| {
                            for _ in 0..draws {
                                rng.next_u64();
                            }
                            Ok::<_, ()>(Decision::new(()))
                        })
                        .unwrap(),
                );
            }
            rows
        };
        assert_eq!(sample(0), sample(10));
    }
}
