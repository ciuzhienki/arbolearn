//! Shared CartPole fits for the search budget study and the latent learner.
//! With hidden velocities, both training and evaluation start from the same two visible coordinates.

use arbolearn::rl::{
    Decision, Discrete, Env, EnvExt, Replay, Runner, Step, Transition, linear::Linear,
    returns::lambda_returns,
};
use arbolearn::rng::Rng;
use arbolearn_envs::CartPole;
use std::convert::Infallible;
use std::num::NonZeroUsize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(crate) type State = [f32; 4];
pub(crate) type View = Discrete<State, usize>;
pub(crate) type Row = Transition<View, usize>;

pub(crate) const GAMMA: f64 = 0.99;
pub(crate) fn features(state: State, action: usize) -> [f64; 5] {
    let [x, v, angle, omega] = state.map(f64::from);
    [x, v, angle, omega, if action == 0 { -1.0 } else { 1.0 }]
}

// Reflecting all four coordinates and swapping left and right preserves the return.
pub(crate) fn quadratic(state: State, action: usize) -> [f64; 15] {
    let [x, v, a, w, u] = features(state, action);
    [
        1.0,
        x * x,
        x * v,
        x * a,
        x * w,
        x * u,
        v * v,
        v * a,
        v * w,
        v * u,
        a * a,
        a * w,
        a * u,
        w * w,
        w * u,
    ]
}

#[derive(Clone)]
pub(crate) struct Forecast {
    pub(crate) delta: Linear<5, 4>,
    pub(crate) returns: Linear<15, 1>,
}

pub(crate) fn changes(rows: &[Row]) -> impl Iterator<Item = ([f64; 5], [f64; 4])> + '_ {
    rows.iter().map(|row| {
        let before = row.observation.state.map(f64::from);
        let mut change = row.next.observation.state.map(f64::from);
        for (x, previous) in change.iter_mut().zip(before) {
            *x -= previous;
        }
        (features(row.observation.state, row.action), change)
    })
}

impl Forecast {
    pub(crate) fn fit(rows: &[Row]) -> Result<Self> {
        let delta = Linear::fit(changes(rows), 1e-6)?;
        // A final partial trajectory has no observed return. Its one-step changes still train the model.
        let last = rows
            .iter()
            .rposition(|row| row.next.end.done())
            .ok_or("no complete episodes")?;
        let (rows, _) = rows.split_at(last + 1);
        let targets = lambda_returns(rows, GAMMA, 1.0, |_| 0.0)?;
        let returns = Linear::fit(
            rows.iter()
                .zip(targets)
                .map(|(row, target)| (quadratic(row.observation.state, row.action), [target])),
            0.01,
        )?;
        Ok(Self { delta, returns })
    }

    pub(crate) fn step(
        &self,
        state: &State,
        action: usize,
    ) -> std::result::Result<Step<View>, &'static str> {
        if action > 1 {
            return Err("invalid push");
        }
        Self::advance(*state, self.delta.predict(features(*state, action)))
    }

    pub(crate) fn advance(
        mut next: State,
        delta: [f64; 4],
    ) -> std::result::Result<Step<View>, &'static str> {
        for (x, dx) in next.iter_mut().zip(delta) {
            *x = (f64::from(*x) + dx) as f32;
        }
        if !next.iter().all(|x| x.is_finite()) {
            return Err("invalid dynamics prediction");
        }
        let [position, _, angle, _] = next;
        Ok(
            if position.abs() > 2.4 || angle.abs() > 12.0_f32.to_radians() {
                Step::terminal(Discrete::new(next, []), 1.0)
            } else {
                Step::new(Discrete::new(next, [0, 1]), 1.0)
            },
        )
    }

    pub(crate) fn q(&self, state: State, action: usize) -> f64 {
        let [q] = self.returns.predict(quadratic(state, action));
        q.clamp(1.0, 1.0 / (1.0 - GAMMA))
    }
}

const OFFSETS: [f32; 5] = [0., -2., -1., 1., 2.];

// Horizontal translation preserves the dynamics and rewards until a boundary.
// Keep a prefix only if its translated ending is known. Never use a successor after a new failure.
pub(crate) fn translated_samples(rows: &[Row], offset: f32, out: &mut Vec<([f64; 15], [f64; 1])>) {
    for episode in rows.split_inclusive(|r| r.next.end.done()) {
        if episode
            .first()
            .is_none_or(|r| (r.observation.state[0] + offset).abs() > 2.4)
        {
            continue;
        }
        let terminal = episode.iter().position(|row| {
            let [x, _, angle, _] = row.next.observation.state;
            (x + offset).abs() > 2.4 || angle.abs() > 12.0_f32.to_radians()
        });
        let Some(prefix) = terminal.and_then(|i| episode.get(..=i)) else {
            continue;
        };
        let mut target = 0.0;
        for step in prefix.iter().rev() {
            let mut state = step.observation.state;
            state[0] += offset;
            target = step.next.reward + GAMMA * target;
            out.push((quadratic(state, step.action), [target]));
        }
    }
}

pub(crate) fn augment(fit: &Forecast, rows: &[Row]) -> Result<Forecast> {
    shifted_fit(fit, rows, OFFSETS)
}

pub(crate) fn shifted_fit(fit: &Forecast, rows: &[Row], offsets: [f32; 5]) -> Result<Forecast> {
    let mut data = Vec::with_capacity(offsets.len() * rows.len());
    for offset in offsets {
        translated_samples(rows, offset, &mut data);
    }
    // Keep the ridge penalty per example constant, including shortened episodes.
    let complete = rows
        .iter()
        .rposition(|r| r.next.end.done())
        .ok_or("incomplete data")?
        + 1;
    let penalty = 0.01 * data.len() as f64 / complete as f64;
    let returns = Linear::fit(data, penalty)?;
    Ok(Forecast {
        delta: fit.delta.clone(),
        returns,
    })
}

pub(crate) type Frame = [f32; 2];
pub(crate) type Visible = Discrete<Frame, usize>;
pub(crate) type Sample = Transition<Visible, usize>;
pub(crate) type Previous = (Frame, usize);

pub(crate) fn task()
-> impl Env<Observation = Visible, Action = usize, Reward = f64, Error = arbolearn_envs::Error> {
    CartPole::default().map_observation(|obs| {
        let [x, _, angle, _] = obs.state;
        Discrete::new([x, angle], obs.actions)
    })
}

pub(crate) fn record(seed: u64, steps: usize) -> Result<Replay<Sample>> {
    let mut runner = Runner::new(task(), seed)
        .with_time_limit(NonZeroUsize::new(CartPole::LIMIT).ok_or("empty limit")?);
    let mut random = |_: &Visible, rng: &mut Rng| {
        Ok::<_, Infallible>(Decision::new(usize::from(rng.open01() > 0.5)))
    };
    let mut rows = Replay::new(NonZeroUsize::new(steps).ok_or("empty replay")?);
    for _ in 0..steps {
        rows.push(runner.step(&mut random)?);
    }
    Ok(rows)
}

pub(crate) fn stream(rows: &Replay<Sample>) -> impl Iterator<Item = (Option<Previous>, &Sample)> {
    (0..rows.len()).filter_map(move |start| {
        let seq = rows.sequence(start, 1, NonZeroUsize::MIN)?;
        let last = seq
            .history()
            .next()
            .map(|r| (r.observation.state, r.action));
        Some((last, seq.steps().next()?))
    })
}

// Express displacements per second. No velocity or acceleration labels.
pub(crate) fn displacement(before: Frame, after: Frame) -> [f64; 2] {
    let [x, a] = before.map(f64::from);
    let [y, b] = after.map(f64::from);
    [50. * (y - x), 50. * (b - a)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    Single,
    TwoFrames,
    TwoFramesAndPush,
}

impl Memory {
    pub(crate) fn features(self, previous: Option<Previous>, current: Frame) -> [f64; 5] {
        let [x, a] = current.map(f64::from);
        let mut result = [x, 0., a, 0., 0.];
        if self != Self::Single
            && let Some((before, push)) = previous
        {
            let [v, w] = displacement(before, current);
            let u = if self == Self::TwoFrames {
                0.
            } else if push == 0 {
                -1.
            } else {
                1.
            };
            result = [x, v, a, w, u];
        }
        result
    }
}

pub(crate) struct Encoder {
    pub(crate) memory: Memory,
    pub(crate) predictor: Linear<5, 2>,
}

impl Encoder {
    pub(crate) fn fit(rows: &Replay<Sample>, memory: Memory) -> Result<Self> {
        let samples = stream(rows).map(|(previous, row)| {
            let frame = row.observation.state;
            let x = memory.features(previous, frame);
            (x, displacement(frame, row.next.observation.state))
        });
        Ok(Self {
            memory,
            predictor: Linear::fit(samples, 1e-6)?,
        })
    }

    pub(crate) fn encode(&self, previous: Option<Previous>, obs: &Visible) -> View {
        let [x, angle] = obs.state;
        let [v, w] = self
            .predictor
            .predict(self.memory.features(previous, obs.state));
        Discrete::new([x, v as f32, angle, w as f32], obs.actions.clone())
    }

    pub(crate) fn planning_model(&self, rows: &Replay<Sample>) -> Result<Forecast> {
        // Only the observed prefix is available at each encoded step. The successor enters the fit as a label, never as part of its own input.
        let latent = stream(rows)
            .map(|(previous, row)| {
                let past = Some((row.observation.state, row.action));
                Transition {
                    observation: self.encode(previous, &row.observation),
                    action: row.action,
                    info: (),
                    next: row
                        .next
                        .clone()
                        .map_observation(|obs| self.encode(past, &obs)),
                }
            })
            .collect::<Vec<_>>();
        augment(&Forecast::fit(&latent)?, &latent)
    }
}
