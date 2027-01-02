//! Paired PPO study using the original dispatch environment. Stage with prepare.py.

use arbolearn::rl::{Discrete, Env, Step, evaluate_batch_with};
use arbolearn::rng::Rng;
use arbolearn_burn::{CategoricalPpo, Mlp, PpoConfig, default_device};

mod pfit;

const TASK: &str = "dispatch";
const HORIZON: usize = JOBS;
const LIMIT: usize = JOBS;
type Task = Queue;
type Learner = CategoricalPpo<Mlp>;
type Sample = arbolearn_burn::ppo::CategoricalRow<[f32; JOBS]>;
fn value(draw: &arbolearn_burn::ppo::CategoricalDraw) -> f64 {
    f64::from(draw.value())
}

const JOBS: usize = 4;
const TRIALS: usize = 512;
type View = Discrete<[f32; JOBS], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

include!("pfit/dispatch_env.rs");

fn score(agent: &Learner, seed: u64) -> Result<pfit::Score> {
    let mut optimum = 0.0;
    let mut exact = 0;
    let report = evaluate_batch_with(
        Queue::default,
        &mut agent.greedy(),
        seed,
        TRIALS,
        JOBS,
        64,
        |_, env, episode, _| {
            let best = env.optimum();
            optimum += best;
            exact += usize::from(-episode.reward == best);
        },
    )?;
    let cost = -report.mean_reward();
    let gap = cost / (optimum / TRIALS as f64) - 1.0;
    Ok(pfit::Score {
        report,
        hits: exact,
        gap: Some(gap),
    })
}

fn make(seed: u64) -> Result<Learner> {
    let device = default_device();
    let model = Mlp::new(JOBS, 48, JOBS + 1, &device, seed)?;
    let agent = CategoricalPpo::new(
        model,
        &device,
        PpoConfig {
            gamma: 1.0,
            lambda: 1.0,
            learning_rate: 0.0025,
            ..Default::default()
        },
    )?;
    Ok(agent)
}

fn main() -> Result<()> {
    pfit::run()
}
