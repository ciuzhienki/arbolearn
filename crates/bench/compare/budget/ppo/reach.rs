//! Paired PPO study using the original reach environment. Stage with prepare.py.

use arbolearn::rl::{End, Env, Step, evaluate_batch_with};
use arbolearn::rng::Rng;
use arbolearn_burn::{Mlp, Ppo, PpoConfig, default_device};

mod pfit;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const TASK: &str = "reach";
const HORIZON: usize = 16;
type Task = Point;
type Learner = Ppo<Mlp, 2>;
type Sample = arbolearn_burn::ppo::Row<View, 2>;
fn value(draw: &arbolearn_burn::ppo::Draw<2>) -> f64 {
    f64::from(draw.estimate().value)
}

const LIMIT: usize = 24;
const TRIALS: usize = 128;

include!("pfit/reach_env.rs");

fn score(agent: &Learner, seed: u64) -> Result<pfit::Score> {
    let mut hits = 0;
    let report = evaluate_batch_with(
        Point::default,
        &mut agent.greedy(),
        seed,
        TRIALS,
        LIMIT,
        32,
        |_, env, episode, _| {
            hits += usize::from(episode.end == End::Terminated && env.settled());
        },
    )?;
    Ok(pfit::Score {
        report,
        hits,
        gap: None,
    })
}

fn make(seed: u64) -> Result<Learner> {
    let device = default_device();
    let model = Mlp::new(4, 48, 3, &device, seed)?;
    let agent = Ppo::new(
        model,
        &device,
        PpoConfig {
            learning_rate: 0.0015,
            gamma: 0.96,
            deviation: 0.35,
            ..Default::default()
        },
    )?;

    Ok(agent)
}

fn main() -> Result<()> {
    pfit::run()
}
