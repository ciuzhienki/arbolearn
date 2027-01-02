//! Stop a cart near the origin. Positions and velocities vary continuously. Run on the Rust CPU backend or build with `--no-default-features --features cuda`.

use arbolearn::rl::control::EpsilonGreedy;
use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};
use arbolearn::rl::{Discrete, End, Env, Runner, Step, evaluate_batch_with, step_batch};
use arbolearn::rng::Rng;
use arbolearn_burn::dqn::Row;
use arbolearn_burn::{Dqn, DqnConfig, Mlp, default_device as device};
use std::num::NonZeroUsize;

#[cfg(feature = "search")]
#[path = "braking/offline.rs"]
mod offline;

type View = Discrete<[f32; 2], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LIMIT: usize = 24;

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Cart {
    position: f64,
    velocity: f64,
}

impl Cart {
    fn stopped(&self) -> bool {
        self.position.abs() <= 0.13 && self.velocity.abs() <= 0.12
    }

    fn view(&self) -> View {
        Discrete::new(
            [self.position as f32, (self.velocity / 0.4) as f32],
            [0, 1, 2],
        )
    }
}

impl Env for Cart {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, Self::Error> {
        let sign = if rng.open01() < 0.5 { 1.0 } else { -1.0 };
        self.position = sign * (0.4 + 0.8 * rng.open01());
        self.velocity = 0.3 * (rng.open01() - 0.5);
        Ok(self.view())
    }

    fn step(
        &mut self,
        action: &usize,
        _: &mut Rng,
    ) -> std::result::Result<Step<View>, Self::Error> {
        if *action > 2 {
            return Err("unknown thrust");
        }
        let thrust = *action as f64 - 1.0;
        let previous = self.position.abs();
        self.velocity = 0.75 * self.velocity + 0.12 * thrust;
        self.position += self.velocity;
        let reward = previous - self.position.abs() - 0.04;
        Ok(if self.stopped() {
            Step::terminal(self.view(), reward + 1.2)
        } else if self.position.abs() > 1.6 {
            Step::terminal(self.view(), reward - 1.0)
        } else {
            Step::new(self.view(), reward)
        })
    }
}

fn score(agent: &Dqn<Mlp>, seed: u64) -> Result<usize> {
    print!("Updates {:4}  ", agent.updates());
    evaluate(&mut agent.policy(EpsilonGreedy::GREEDY), seed)
}

fn evaluate<P>(policy: &mut P, seed: u64) -> Result<usize>
where
    P: arbolearn::rl::BatchPolicy<View, Action = usize>,
    P::Error: std::fmt::Debug + 'static,
{
    let mut success = 0;
    let mut distance = 0.;
    let report = evaluate_batch_with(
        Cart::default,
        policy,
        seed,
        128,
        LIMIT,
        32,
        |_, env, episode, _| {
            distance += env.position.abs();
            success += usize::from(episode.end == End::Terminated && env.stopped());
        },
    )?;
    let failed = report.episodes().len() - success - report.truncated();
    println!(
        "stopped {success:3}/128  escaped {failed:3}  timed out {:3}  mean reward {:+.6}  steps {:.5}  distance {:.6}",
        report.truncated(),
        report.mean_reward(),
        report.mean_length(),
        distance / report.episodes().len() as f64
    );
    Ok(success)
}

fn experiment(seed: u64) -> Result<(usize, usize)> {
    let device = device();
    let model = Mlp::new(2, 32, 3, &device, seed)?;
    let config = DqnConfig {
        gamma: 0.95,
        learning_rate: 0.004,
        sync_every: 50,
        ..Default::default()
    };
    let mut agent = Dqn::new(model, &device, config)?;
    let before = score(&agent, 913)?;
    let limit = NonZeroUsize::new(LIMIT).ok_or("empty time limit")?;
    let mut starts = Rng::new(seed + 1);
    let mut runners = (0..8)
        .map(|_| Runner::new(Cart::default(), starts.next_u64()).with_time_limit(limit))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 4096,
            warmup: 128,
            every: 8,
            updates: 4,
            batch_size: 32,
        },
        seed + 2,
    )?;
    for round in 0..600 {
        let epsilon = (1.0 - round as f64 / 380.0).max(0.05);
        let mut actor = agent.policy(EpsilonGreedy::new(epsilon)?);
        step_batch(&mut runners, &mut actor, &mut rows)?;
        // This DQN samples individual transitions. For sequence replay, keep a buffer per lane or append whole episodes before switching lanes.
        replay.extend(rows.drain(..));
        // Keep the initial rate while exploring. Reduce it over the last 240 rounds without resetting Adam.
        let progress = ((round as f64 - 359.0) / 240.0).clamp(0.0, 1.0);
        let rate = config.learning_rate - 0.0036 * progress;
        let mut update = |batch: &[&Row<[f32; 2]>]| agent.update_with_rate(batch, rate);
        while replay.update(&mut update)?.is_some() {}
    }
    Ok((before, score(&agent, 913)?))
}

fn main() -> Result<()> {
    #[cfg(feature = "search")]
    if let Some(
        mode @ ("--priority-curve"
        | "--priority-schedule"
        | "--priority-windows"
        | "--priority-depth"
        | "--priority-select"
        | "--offline"
        | "--offline-audit"
        | "--offline-baseline"
        | "--offline-double"
        | "--offline-plan"),
    ) = std::env::args().nth(1).as_deref()
    {
        let mut args = std::env::args().skip(2).peekable();
        let evaluation = if args.next_if(|s| s == "--eval").is_some() {
            args.next().ok_or("missing evaluation seed")?.parse()?
        } else {
            913
        };
        let seeds: Vec<_> = args
            .map(|s| s.parse())
            .collect::<std::result::Result<_, _>>()?;
        let seeds = if seeds.is_empty() {
            &[31]
        } else {
            seeds.as_slice()
        };
        if mode == "--priority-select" {
            return offline::priority::windows::select(seeds, evaluation);
        }
        if matches!(mode, "--priority-windows" | "--priority-depth") {
            return offline::priority::windows::compare(
                seeds,
                evaluation,
                mode == "--priority-depth",
            );
        }
        if mode.starts_with("--priority-") {
            return offline::priority::compare(seeds, evaluation, mode == "--priority-schedule");
        }
        return offline::compare(seeds, mode, evaluation);
    }
    if std::env::args().nth(1).is_some() {
        return Err(
            "use --priority-curve, --priority-schedule, --priority-windows, --priority-depth, --priority-select, --offline, --offline-audit, --offline-baseline, --offline-double, or --offline-plan, optionally followed by --eval N and training seeds, with the search feature".into(),
        );
    }
    experiment(31)?;
    Ok(())
}

#[test]
fn learns_to_brake_on_a_separate_sequence_of_starts() -> Result<()> {
    for seed in [31, 97, 148] {
        let (before, after) = experiment(seed)?;
        assert!(
            after >= 96 && after >= before + 64,
            "seed {seed}, {before} to {after}"
        );
    }
    Ok(())
}
