//! `Acrobot` with coupled equations for the two links, integrated by one 0.2 s RK4 step.

use super::{
    Discrete, Env, Error, PI, Rng, Space, Spec, Step, TAU, Task, discrete_step, symmetric, view,
};

/// Apply -1, 0, or +1 torque at the elbow. The observation contains the cosine and sine of each joint angle followed by the two angular velocities.
#[derive(Clone, Debug, Default)]
pub struct Acrobot(Option<[f64; 4]>);

impl Acrobot {
    pub const LIMIT: usize = 500;

    pub fn state(&self) -> Option<[f64; 4]> {
        self.0
    }

    fn observe([a, b, da, db]: [f64; 4]) -> [f32; 6] {
        [a.cos(), a.sin(), b.cos(), b.sin(), da, db].map(|x| x as f32)
    }
}

fn derivative([a, b, da, db]: [f64; 4], torque: f64) -> [f64; 4] {
    // Unit lengths, masses, and moments of inertia. Both centers of mass are halfway along the links.
    let (s, c) = b.sin_cos();
    let inertia = 3.5 + c;
    let coupling = 1.25 + 0.5 * c;
    let gravity = 4.9 * (a + b).sin();
    let load = 14.7 * a.sin() + gravity - s * db * (da + 0.5 * db);
    let elbow = (torque - gravity - 0.5 * s * da * da + coupling * load / inertia)
        / (1.25 - coupling * coupling / inertia);
    [da, db, -(load + coupling * elbow) / inertia, elbow]
}

fn integrate(state: [f64; 4], torque: f64) -> [f64; 4] {
    let step = |rate: [f64; 4], dt: f64| {
        let mut next = state;
        for (value, slope) in next.iter_mut().zip(rate) {
            *value += dt * slope;
        }
        next
    };
    let a = derivative(state, torque);
    let b = derivative(step(a, 0.1), torque);
    let c = derivative(step(b, 0.1), torque);
    let d = derivative(step(c, 0.2), torque);
    let mut full = a;
    for (((k, b), c), d) in full.iter_mut().zip(b).zip(c).zip(d) {
        *k += 2.0 * (b + c) + d;
    }
    let [a, b, da, db] = step(full, 0.2 / 6.0);
    let wrap = |r: f64| (r + PI).rem_euclid(TAU) - PI;
    [
        wrap(a),
        wrap(b),
        da.clamp(-4.0 * PI, 4.0 * PI),
        db.clamp(-9.0 * PI, 9.0 * PI),
    ]
}

impl Task for Acrobot {
    fn spec(&self) -> Spec {
        Spec::new(
            "Acrobot-v1",
            symmetric(&[1.0, 1.0, 1.0, 1.0, (4.0 * PI) as f32, (9.0 * PI) as f32]),
            Space::Discrete(3),
            Self::LIMIT,
        )
    }
}

impl Env for Acrobot {
    type Observation = Discrete<[f32; 6], usize>;
    type Action = usize;
    type Reward = f64;
    type Error = Error;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Error> {
        let state = std::array::from_fn(|_| 0.2 * rng.open01() - 0.1);
        self.0 = Some(state);
        Ok(view(Self::observe(state), 3))
    }

    fn step(&mut self, &action: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, Error> {
        let state = self.0.ok_or(Error::NeedsReset)?;
        if action > 2 {
            return Err(Error::InvalidAction);
        }
        let next = integrate(state, action as f64 - 1.0);
        let [a, b, _, _] = next;
        let done = -a.cos() - (a + b).cos() > 1.0;
        self.0 = (!done).then_some(next);
        Ok(discrete_step(
            Self::observe(next),
            3,
            if done { 0.0 } else { -1.0 },
            done,
        ))
    }
}
