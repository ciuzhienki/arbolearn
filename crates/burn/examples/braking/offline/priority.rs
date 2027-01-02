//! Hold the offline data, initial network, target lag and number of draws
//! fixed. Only the conditional distribution of draws and weights change.

use super::{BATCH, Dqn, DqnConfig, GAMMA, Mlp, Result, Sample, collect, device, score};
use arbolearn::rl::training::{PrioritizedTrainer, ReplayConfig};
use arbolearn::root::Rule;
use std::num::NonZeroU64;
use std::time::{Duration, Instant};

#[path = "priority/windows.rs"]
pub(crate) mod windows;

const UPDATES: [usize; 5] = [64, 128, 256, 512, 1024];

fn mass(error: f32, alpha: f64) -> NonZeroU64 {
    // Give unseen samples the weight of a unit error. Keep a small floor
    // on the error **before** applying the exponent.
    let n = (1024.0 * (0.01 + f64::from(error.abs())).powf(alpha)).round();
    NonZeroU64::new(n as u64).unwrap_or(NonZeroU64::MIN)
}

// Keep the first four target intervals identical. Either change the
// optimizer rate, change the root backup or apply both interventions.
#[derive(Clone, Copy)]
struct Schedule {
    anneal: bool,
    soften: bool,
}

impl Schedule {
    fn step(self, completed: u64) -> (f64, Rule) {
        let t = ((completed as f64 - 256.) / 768.).clamp(0., 1.);
        let rate = if self.anneal {
            0.003 * (1. - 0.9 * t)
        } else {
            0.003
        };
        let rule = if self.soften && completed >= 256 {
            Rule::EpsilonGreedy(0.1)
        } else {
            Rule::Argmax
        };
        (rate, rule)
    }
}

fn network(seed: u64) -> Result<Dqn<Mlp>> {
    let device = device();
    let model = Mlp::new(2, 32, 3, &device, seed)?;
    Ok(Dqn::new(
        model,
        &device,
        DqnConfig {
            gamma: GAMMA,
            learning_rate: 0.003,
            sync_every: 64,
            ..Default::default()
        },
    )?)
}

fn train(
    rows: &[Sample],
    seed: u64,
    evaluation: u64,
    alpha: f64,
    beta: f64,
    schedule: Schedule,
) -> Result<()> {
    let mut agent = network(seed)?;
    let mut replay = PrioritizedTrainer::new(
        ReplayConfig::offline(
            rows.len(),
            *UPDATES.last().ok_or("no update budgets")?,
            BATCH,
        )?,
        seed.wrapping_add(2),
    )?;
    let initial = mass(1., 0.5);
    for row in rows {
        replay.push(row, initial);
    }
    let mut elapsed = Duration::ZERO;
    let mut weights = Vec::with_capacity(BATCH);
    for budget in UPDATES {
        let start = Instant::now();
        while replay.completed() < budget as u64 {
            replay
                .update(|draws, next| {
                    let batch = draws.iter().map(|s| *s.row).collect::<Vec<_>>();
                    let (rate, rule) = schedule.step(agent.updates());
                    let step = agent.at_rate(rate);
                    if alpha == 0. {
                        // Leave masses unchanged. This also gives every policy
                        // the exact same first batch and optimizer state.
                        return step.bootstrap(&batch, rule);
                    }
                    weights.clear();
                    weights.extend(draws.iter().map(|s| s.uniform_weight.powf(beta)));
                    let report = step.weighted_bootstrap(&batch, &weights, rule)?;
                    for (slot, error) in next.iter_mut().zip(report.errors) {
                        *slot = mass(error, alpha);
                    }
                    Ok(report.update)
                })?
                .ok_or("replay stopped early")?;
        }
        elapsed += start.elapsed();
        print!(
            "seed {seed} alpha {alpha:.1} beta {beta:.1} anneal {} soften {} train_ms {:.2}  ",
            schedule.anneal,
            schedule.soften,
            elapsed.as_secs_f64() * 1000.
        );
        score(&agent, evaluation)?;
    }
    Ok(())
}

pub(crate) fn compare(seeds: &[u64], evaluation: u64, schedules: bool) -> Result<()> {
    let mut methods = if schedules {
        vec![(0., 0.), (1., 1.)]
    } else {
        vec![
            (0., 0.),
            (0.5, 0.),
            (0.5, 0.5),
            (0.5, 1.),
            (1., 0.),
            (1., 0.5),
            (1., 1.),
        ]
    };
    let mut variants = if schedules { vec![0, 1, 2, 3] } else { vec![0] };
    for &seed in seeds {
        let rows = collect(seed.wrapping_add(1))?;
        for &variant in &variants {
            let schedule = Schedule {
                anneal: variant & 1 != 0,
                soften: variant & 2 != 0,
            };
            for &(alpha, beta) in &methods {
                train(&rows, seed, evaluation, alpha, beta, schedule)?;
            }
        }
        variants.rotate_left(1);
        methods.rotate_left(1);
    }
    Ok(())
}
