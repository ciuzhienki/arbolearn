//! Distill MCTS recommendations with or without an auxiliary objective.
//! See crates/bench/compare/representation/auxiliary/protocol.md for the frozen design.

use arbolearn::{
    rl::{Decision, Discrete, Env, EnvExt, Report, Runner, Transition, evaluate, evaluate_batch},
    rng::Rng,
};
use arbolearn_burn::{Device, default_device};
use arbolearn_envs::{CartPole, Error, Pendulum};
use serde_json::{Value, json};
use std::num::NonZeroUsize;

#[path = "auxiliary/fit.rs"]
mod fit;
#[path = "auxiliary/horizon.rs"]
mod horizon;
#[path = "../../bench/compare/representation/observation.rs"]
mod observation;
#[path = "auxiliary/paths.rs"]
mod paths;
#[path = "auxiliary/teacher.rs"]
mod teacher;
use observation::{Frame, View, pendulum, pole};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Row = Transition<Frame, usize>;
const STARTS: usize = 32;
const TRAIN: usize = 2048;
const DIAGNOSTIC: usize = 512;
const BATCH: usize = 32;

#[derive(Clone, Copy, Debug)]
enum Task {
    Cart,
    Pendulum,
}

trait Control: Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone {}
impl<E: Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone> Control
    for E
{
}

fn torque(action: &usize) -> [f32; 1] {
    [2. * (*action as f32 - 1.)]
}

fn cart() -> impl Control {
    CartPole::default().with_memory(None, |p, _, obs| pole(p, obs.state))
}

fn swing() -> impl Control {
    Pendulum::default()
        .map_action(torque)
        .with_memory(None, |p, _, obs| pendulum(p, obs))
}

impl Task {
    fn width(self) -> usize {
        match self {
            Self::Cart => 2,
            Self::Pendulum => 3,
        }
    }

    fn limit(self) -> usize {
        match self {
            Self::Cart => CartPole::LIMIT,
            Self::Pendulum => Pendulum::LIMIT,
        }
    }

    fn menu<S>(self, state: S) -> Discrete<S, usize> {
        Discrete::new(state, (0..self.width()).collect::<Vec<_>>())
    }

    fn uniform(self, _: &Frame, rng: &mut Rng) -> Result<Decision<usize>> {
        Ok(Decision::new(rng.index(self.width()).ok_or("empty task")?))
    }

    fn collect(self, env: impl Control, seed: u64, n: usize) -> Result<Vec<Row>> {
        let cap = NonZeroUsize::new(self.limit()).ok_or("empty limit")?;
        let mut runner = Runner::new(env, seed).with_time_limit(cap);
        let mut random = |s: &Frame, r: &mut Rng| self.uniform(s, r);
        (0..n).map(|_| Ok(runner.step(&mut random)?)).collect()
    }
}

struct Block<E> {
    task: Task,
    env: E,
    seed: u64,
}

impl<E: Control> Block<E> {
    fn run(&self, device: &Device, study: Study) -> Result<Value> {
        match study {
            Study::Collection => return self.collection(device),
            Study::Horizon => return self.horizon(),
            Study::Frontier => return self.frontier(),
            Study::Order => return self.order(),
            Study::Effort => return self.effort(),
            Study::Forest => return self.forest(),
            Study::Packets => return self.packets(),
            Study::Motion => {}
        }
        let t = self.task;
        let seed = self.seed;
        let train = t.collect(self.env.clone(), seed, TRAIN)?;
        let diagnostic = t.collect(self.env.clone(), seed + 1, DIAGNOSTIC)?;
        let labels = self.labels(&train, &diagnostic)?;
        let mut random = |s: &Frame, r: &mut Rng| t.uniform(s, r);
        let uniform = evaluate(self.env.clone(), &mut random, seed + 3, STARTS, t.limit())?;
        let teacher = self.reference(seed + 3)?;
        let mut students = Vec::new();
        for view in [View::Position, View::History, View::Full] {
            students.push(self.fit(device, view, (&train, &diagnostic), &labels)?);
        }
        Ok(json!({
            "task":format!("{t:?}"), "seed":seed,
            "labels":labels.summary, "teacher":teacher, "uniform":score(&uniform),
            "students":students,
        }))
    }
}

fn score(report: &Report) -> Value {
    json!({
        "rewards":report.episodes().iter().map(|e| e.reward).collect::<Vec<_>>(),
        "steps":report.episodes().iter().map(|e| e.steps).collect::<Vec<_>>(),
        "limits":report.truncated(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Study {
    Motion,
    Collection,
    Horizon,
    Frontier,
    Order,
    Effort,
    Forest,
    Packets,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (study, start) = match (args.next().as_deref(), args.next().as_deref(), args.next()) {
        (None, None, None) => (Study::Motion, 36_000_000),
        (Some("--collection"), None, None) => (Study::Collection, 37_000_000),
        (Some("--horizon"), None, None) => (Study::Horizon, 38_000_000),
        (Some("--frontier"), None, None) => (Study::Frontier, 39_000_000),
        (Some("--order"), None, None) => (Study::Order, 40_000_000),
        (Some("--effort"), None, None) => (Study::Effort, 41_000_000),
        (Some("--forest"), None, None) => (Study::Forest, 42_000_000),
        (Some("--forest-repeat"), None, None) => (Study::Forest, 43_000_000),
        (Some("--packets"), None, None) => (Study::Packets, 44_000_000),
        (Some("--packets-repeat"), None, None) => (Study::Packets, 45_000_000),
        (Some("--packets"), Some("confirmation"), None) => (Study::Packets, 46_000_000),
        (Some("--packets"), Some("holdout"), None) => (Study::Packets, 47_000_000),
        _ => {
            return Err(
                "usage: auxiliary [--collection|--horizon|--frontier|--order|--effort|--forest|--forest-repeat|--packets [confirmation|holdout]|--packets-repeat]".into(),
            );
        }
    };
    let device = default_device();
    let mut failed = false;
    for b in 0..8 {
        let base = start + 100 * b;
        for (task, seed) in [(Task::Cart, base), (Task::Pendulum, base + 10_000)] {
            let result = match task {
                Task::Cart => Block {
                    task,
                    env: cart(),
                    seed,
                }
                .run(&device, study),
                Task::Pendulum => Block {
                    task,
                    env: swing(),
                    seed,
                }
                .run(&device, study),
            };
            let report = result.unwrap_or_else(|error| {
                failed = true;
                json!({"task":format!("{task:?}"),"seed":seed,"error":error.to_string()})
            });
            println!("{report}");
        }
    }
    if failed {
        return Err("one or more study blocks failed".into());
    }
    Ok(())
}
