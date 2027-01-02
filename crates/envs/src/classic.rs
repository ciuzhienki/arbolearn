//! Classical control tasks. Coordinates follow the default Gymnasium actions and observations.
//! Initial states use the supplied Rust stream. Dynamics use double precision internally unless noted.

use crate::{Error, Space, Spec, Task, discrete_step, force, view};
use arbolearn::rl::{Discrete, Env, Step};
use arbolearn::rng::Rng;
use std::f64::consts::{PI, TAU};

mod acrobot;
pub use acrobot::Acrobot;

fn symmetric(upper: &[f32]) -> Space {
    Space::Box(upper.iter().map(|&b| [-b, b]).collect())
}

/// Accelerate a cart left (0) or right (1) and keep the pole upright.
#[derive(Clone, Debug, Default)]
pub struct CartPole(Option<[f64; 4]>);

impl CartPole {
    pub const LIMIT: usize = 500;

    /// Position, linear velocity, angle, and angular velocity while the episode is open.
    pub fn state(&self) -> Option<[f64; 4]> {
        self.0
    }

    /// Start at a specified position, velocity, tilt and angular velocity.
    /// This preserves the double precision state used by [`Self::simulate`].
    /// Use [`arbolearn::rl::EnvExt::reset_with`] to sample a new distribution.
    ///
    /// # Errors
    ///
    /// Rejects a terminal state or a coordinate outside the finite observation
    /// range without changing the current episode.
    pub fn reset_to(&mut self, state: [f64; 4]) -> Result<Discrete<[f32; 4], usize>, Error> {
        let observation = state.map(|x| x as f32);
        if Self::terminal(state) || !observation.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidState);
        }
        self.0 = Some(state);
        Ok(view(observation, 2))
    }

    fn terminal([position, _, tilt, _]: [f64; 4]) -> bool {
        position.abs() > 2.4 || tilt.abs() > 12.0_f64.to_radians()
    }

    /// Apply one push to an active state without moving the environment. Uses the same physics as [`Env::step`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidAction`] for actions other than zero and one.
    pub fn simulate(state: [f64; 4], action: usize) -> Result<Step<[f64; 4]>, Error> {
        let [x, v, angle, omega] = state;
        let force = match action {
            0 => -10.0,
            1 => 10.0,
            _ => return Err(Error::InvalidAction),
        };
        let (s, c) = angle.sin_cos();
        // Eliminate the cart acceleration first. The order matters over long open-loop traces near the unstable equilibrium.
        let mass = 1.1;
        let base = (force + 0.05 * omega.powi(2) * s) / mass;
        let effective = 0.5 * (4.0 / 3.0 - 0.1 * c.powi(2) / mass);
        let angular = (9.8 * s - c * base) / effective;
        let acceleration = base - 0.05 * angular * c / mass;
        let dt = 0.02;
        let state = [
            x + dt * v,
            v + dt * acceleration,
            angle + dt * omega,
            omega + dt * angular,
        ];
        Ok(if Self::terminal(state) {
            Step::terminal(state, 1.0)
        } else {
            Step::new(state, 1.0)
        })
    }
}

impl Task for CartPole {
    fn spec(&self) -> Spec {
        Spec::new(
            "CartPole-v1",
            symmetric(&[4.8, f32::INFINITY, 24_f32.to_radians(), f32::INFINITY]),
            Space::Discrete(2),
            Self::LIMIT,
        )
    }
}

impl Env for CartPole {
    type Observation = Discrete<[f32; 4], usize>;
    type Action = usize;
    type Reward = f64;
    type Error = Error;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Error> {
        let state = std::array::from_fn(|_| 0.1 * rng.open01() - 0.05);
        self.reset_to(state)
    }

    fn step(&mut self, &action: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, Error> {
        let step = Self::simulate(self.0.ok_or(Error::NeedsReset)?, action)?;
        self.0 = (!step.end.done()).then_some(step.observation);
        let choices = if step.end.done() { 0 } else { 2 };
        Ok(step.map_observation(|state| view(state.map(|x| x as f32), choices)))
    }
}

/// Apply a physical torque in [-2, 2]. Observe [cos(angle), sin(angle), angular velocity].
#[derive(Clone, Debug, Default)]
pub struct Pendulum(Option<[f64; 2]>);

impl Pendulum {
    pub const LIMIT: usize = 200;

    pub fn state(&self) -> Option<[f64; 2]> {
        self.0
    }

    /// Advance an angle and angular velocity by one physical torque without moving the environment.
    ///
    /// # Errors
    ///
    /// Requires a finite angle, a speed in `[-8, 8]` and a torque in `[-2, 2]`.
    pub fn simulate(
        [angle, velocity]: [f64; 2],
        [action]: [f32; 1],
    ) -> Result<Step<[f64; 2]>, Error> {
        if !angle.is_finite() || !(-8.0..=8.0).contains(&velocity) {
            return Err(Error::InvalidState);
        }
        let torque = force(action, 2.0)?;
        let deviation = (angle + PI).rem_euclid(TAU) - PI;
        let cost = deviation.powi(2) + 0.1 * velocity.powi(2) + 0.001 * torque.powi(2);
        // Semi-implicit Euler. Match the reference's f32 torque contribution before adding the f64 gravity term.
        let speed =
            (velocity + 0.05 * (15.0 * angle.sin() + f64::from(3.0 * action))).clamp(-8.0, 8.0);
        let state = [angle + 0.05 * speed, speed];
        Ok(Step::new(state, -cost))
    }

    /// Predict from the public observation. Reconstructing the angle loses the precision already rounded off by observation. Use [`Self::simulate`] to retain full precision within a rollout.
    ///
    /// # Errors
    ///
    /// Requires a point on the unit circle to observation precision, a legal speed, and a legal torque.
    pub fn predict([cos, sin, speed]: [f32; 3], action: [f32; 1]) -> Result<Step<[f32; 3]>, Error> {
        let radius_squared = cos * cos + sin * sin;
        if !(1.0 - 2. * f32::EPSILON..=1.0 + 2. * f32::EPSILON).contains(&radius_squared) {
            return Err(Error::InvalidState);
        }
        let state = [f64::from(sin).atan2(f64::from(cos)), f64::from(speed)];
        Ok(Self::simulate(state, action)?.map_observation(Self::observe))
    }

    /// Convert a simulation state to the public observation.
    pub fn observe([angle, velocity]: [f64; 2]) -> [f32; 3] {
        [angle.cos() as f32, angle.sin() as f32, velocity as f32]
    }
}

impl Task for Pendulum {
    fn spec(&self) -> Spec {
        Spec::new(
            "Pendulum-v1",
            symmetric(&[1.0, 1.0, 8.0]),
            symmetric(&[2.0]),
            Self::LIMIT,
        )
    }
}

impl Env for Pendulum {
    type Observation = [f32; 3];
    type Action = [f32; 1];
    type Reward = f64;
    type Error = Error;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Error> {
        let state = [TAU * rng.open01() - PI, 2.0 * rng.open01() - 1.0];
        self.0 = Some(state);
        Ok(Self::observe(state))
    }

    fn step(
        &mut self,
        &[action]: &[f32; 1],
        _: &mut Rng,
    ) -> Result<Step<Self::Observation>, Error> {
        let step = Self::simulate(self.0.ok_or(Error::NeedsReset)?, [action])?;
        self.0 = Some(step.observation);
        Ok(step.map_observation(Self::observe))
    }
}

fn car_space() -> Space {
    Space::Box(vec![[-1.2, 0.6], [-0.07, 0.07]])
}

fn drive([position, velocity]: [f64; 2], throttle: f64) -> [f64; 2] {
    let mut v = (velocity + throttle - 0.0025 * (3.0 * position).cos()).clamp(-0.07, 0.07);
    let x = (position + v).clamp(-1.2, 0.6);
    if x == -1.2 && v < 0.0 {
        v = 0.0;
    }
    [x, v]
}

/// Discrete mountain car. Push left (0), coast (1), or push right (2).
#[derive(Clone, Debug, Default)]
pub struct MountainCar(Option<[f64; 2]>);

impl MountainCar {
    pub const LIMIT: usize = 200;
    pub fn state(&self) -> Option<[f64; 2]> {
        self.0
    }
}

impl Task for MountainCar {
    fn spec(&self) -> Spec {
        Spec::new(
            "MountainCar-v0",
            car_space(),
            Space::Discrete(3),
            Self::LIMIT,
        )
    }
}

impl Env for MountainCar {
    type Observation = Discrete<[f32; 2], usize>;
    type Action = usize;
    type Reward = f64;
    type Error = Error;
    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Error> {
        let state = [-0.6 + 0.2 * rng.open01(), 0.0];
        self.0 = Some(state);
        Ok(view(state.map(|x| x as f32), 3))
    }
    fn step(&mut self, &action: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, Error> {
        let state = self.0.ok_or(Error::NeedsReset)?;
        if action > 2 {
            return Err(Error::InvalidAction);
        }
        let state = drive(state, (action as f64 - 1.0) * 0.001);
        let [x, v] = state;
        let done = x >= 0.5 && v >= 0.0;
        self.0 = (!done).then_some(state);
        Ok(discrete_step(state.map(|x| x as f32), 3, -1.0, done))
    }
}

/// Continuous mountain car with a quadratic fuel penalty. Positions and velocities are stored at observation precision.
#[derive(Clone, Debug, Default)]
pub struct MountainCarContinuous(Option<[f32; 2]>);

impl MountainCarContinuous {
    pub const LIMIT: usize = 999;

    /// Predict one step at the same precision as the real task, without mutating a live car.
    ///
    /// # Errors
    ///
    /// Requires a state in the task's observation space and a throttle in `[-1, 1]`.
    pub fn simulate(state: [f32; 2], [action]: [f32; 1]) -> Result<Step<[f32; 2]>, Error> {
        let [x, speed] = state;
        if !(-1.2..=0.6).contains(&x) || !(-0.07..=0.07).contains(&speed) {
            return Err(Error::InvalidState);
        }
        let throttle = force(action, 1.0)?;
        let state = drive(state.map(f64::from), 0.0015 * throttle);
        let [x, v] = state;
        let done = x >= 0.45 && v >= 0.0;
        let state = state.map(|x| x as f32);
        let reward = if done { 100.0 } else { 0.0 } - 0.1 * throttle.powi(2);
        Ok(if done {
            Step::terminal(state, reward)
        } else {
            Step::new(state, reward)
        })
    }

    pub fn state(&self) -> Option<[f32; 2]> {
        self.0
    }
}

impl Task for MountainCarContinuous {
    fn spec(&self) -> Spec {
        Spec::new(
            "MountainCarContinuous-v0",
            car_space(),
            symmetric(&[1.0]),
            Self::LIMIT,
        )
    }
}

impl Env for MountainCarContinuous {
    type Observation = [f32; 2];
    type Action = [f32; 1];
    type Reward = f64;
    type Error = Error;
    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Error> {
        let state = [(-0.6 + 0.2 * rng.open01()) as f32, 0.0];
        self.0 = Some(state);
        Ok(state)
    }
    fn step(
        &mut self,
        &[action]: &[f32; 1],
        _: &mut Rng,
    ) -> Result<Step<Self::Observation>, Error> {
        let step = Self::simulate(self.0.ok_or(Error::NeedsReset)?, [action])?;
        self.0 = (!step.end.done()).then_some(step.observation);
        Ok(step)
    }
}

#[cfg(test)]
mod tests;
