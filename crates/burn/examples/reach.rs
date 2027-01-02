//! Learn continuous acceleration in two dimensions. Each rollout contains partial episodes and may span several resets.

use arbolearn::rl::{End, Env, Runner, Step, collect_batch, evaluate_batch_with};
use arbolearn::rng::Rng;
use arbolearn_burn::{Mlp, Ppo, PpoConfig, default_device};
use std::num::NonZeroUsize;

#[cfg(feature = "search")]
#[path = "reach/search.rs"]
mod search;

#[derive(Clone, Copy, Debug)]
enum Method {
    Ppo,
    #[cfg(feature = "search")]
    Sweep,
    #[cfg(feature = "search")]
    Tree,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LIMIT: usize = 24;
const TRIALS: usize = 128;

#[derive(Clone, Copy, Debug)]
struct View {
    features: [f32; 4],
    #[cfg(feature = "search")]
    state: Point,
}

impl AsRef<[f32]> for View {
    fn as_ref(&self) -> &[f32] {
        &self.features
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Point {
    position: [f32; 2],
    velocity: [f32; 2],
}

fn length([x, y]: [f32; 2]) -> f32 {
    x.hypot(y)
}

impl Point {
    fn settled(&self) -> bool {
        length(self.position) < 0.12 && length(self.velocity) < 0.09
    }

    fn view(&self) -> View {
        let [x, y] = self.position;
        let [vx, vy] = self.velocity;
        View {
            features: [x, y, vx / 0.4, vy / 0.4],
            #[cfg(feature = "search")]
            state: *self,
        }
    }
}

impl Env for Point {
    type Observation = View;
    type Action = [f32; 2];
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, Self::Error> {
        let (x, y) = (std::f64::consts::TAU * rng.open01()).sin_cos();
        let distance = 0.5 + 0.75 * rng.open01();
        self.position = [(x * distance) as f32, (y * distance) as f32];
        self.velocity = std::array::from_fn(|_| 0.2 * rng.open01() as f32 - 0.1);
        Ok(self.view())
    }

    fn step(
        &mut self,
        action: &[f32; 2],
        _: &mut Rng,
    ) -> std::result::Result<Step<View>, Self::Error> {
        if action.iter().any(|a| !(-1.0..=1.0).contains(a)) {
            return Err("expected finite controls in [-1,1]");
        }
        let before = length(self.position);
        for ((x, v), &a) in self.position.iter_mut().zip(&mut self.velocity).zip(action) {
            *v = 0.6 * *v + 0.18 * a;
            *x += *v;
        }
        let distance = length(self.position);
        let reward = f64::from(
            2.0 * (before - distance) - 0.2 * distance - 0.025 * length(*action).powi(2) - 0.02,
        );
        Ok(if self.settled() {
            Step::terminal(self.view(), reward + 1.0)
        } else if distance > 2.0 {
            Step::terminal(self.view(), reward - 2.0)
        } else {
            Step::new(self.view(), reward)
        })
    }
}

fn score(agent: &Ppo<Mlp, 2>) -> Result<usize> {
    let mut hits = 0;
    let report = evaluate_batch_with(
        Point::default,
        &mut agent.greedy(),
        8731,
        TRIALS,
        LIMIT,
        32,
        |_, env, episode, _| {
            hits += usize::from(episode.end == End::Terminated && env.settled());
        },
    )?;
    println!(
        "Reached {hits}/{TRIALS}, mean return {:+.3}, mean length {:.2}",
        report.mean_reward(),
        report.mean_length()
    );
    Ok(hits)
}

fn experiment(seed: u64, method: Method, rounds: usize) -> Result<(usize, usize)> {
    let device = default_device();
    let model = Mlp::new(4, 48, 3, &device, seed)?;
    let mut agent = Ppo::new(
        model,
        &device,
        PpoConfig {
            learning_rate: 0.0015,
            gamma: 0.96,
            deviation: 0.35,
            ..Default::default()
        },
    )?;
    let before = score(&agent)?;
    let mut streams = Rng::new(seed.wrapping_add(1));
    let mut shuffling = streams.fork();
    let limit = NonZeroUsize::new(LIMIT).ok_or("empty budget")?;
    let mut runners = (0..16)
        .map(|_| Runner::new(Point::default(), streams.next_u64()).with_time_limit(limit))
        .collect::<Vec<_>>();
    let mut lanes = Vec::new();
    let mut count = 0;
    let mut steps = 0;
    #[cfg(feature = "search")]
    let mut planning = streams.fork();
    let mut simulated = 0usize;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        collect_batch(&mut runners, &mut agent.policy(), 16, &mut lanes)?;
        let (report, calls) = match method {
            Method::Ppo => (agent.update(&lanes, &mut shuffling)?, 0),
            #[cfg(feature = "search")]
            Method::Sweep | Method::Tree => {
                search::teach(method, &mut agent, &lanes, &mut planning, &mut shuffling)?
            }
        };
        simulated += calls;
        count += report.samples;
        steps += report.steps;
    }
    println!(
        "{method:?} seed={seed} decisions={count} model_steps={simulated} updates={steps} time={:.3}s",
        start.elapsed().as_secs_f64()
    );
    Ok((before, score(&agent)?))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next();
    let rounds = args.next().map(|x| x.parse()).transpose()?.unwrap_or(80);
    let seed = args.next().map(|x| x.parse()).transpose()?.unwrap_or(29);
    if rounds == 0 || args.next().is_some() {
        return Err("expected a positive round count and an optional seed".into());
    }
    match mode.as_deref() {
        None | Some("--ppo") => { experiment(seed, Method::Ppo, rounds)?; }
        #[cfg(feature = "search")]
        Some("--sweep") => { experiment(seed, Method::Sweep, rounds)?; }
        #[cfg(feature = "search")]
        Some("--tree") => { experiment(seed, Method::Tree, rounds)?; }
        #[cfg(feature = "search")]
        Some("--compare") => {
            for method in [Method::Ppo, Method::Sweep, Method::Tree] {
                experiment(seed, method, rounds)?;
            }
        }
        _ => return Err("reach [--ppo|--sweep|--tree|--compare] [rounds] [seed]. Enable the search feature for planning.".into()),
    }
    Ok(())
}

#[test]
fn learns_to_settle_from_fresh_directions() -> Result<()> {
    for seed in [29, 73, 127] {
        let (before, after) = experiment(seed, Method::Ppo, 80)?;
        assert!(
            after >= 96 && after >= before + 64,
            "seed {seed}, {before} to {after}"
        );
    }
    Ok(())
}
