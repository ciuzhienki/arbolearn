//! Four independent scored draws in one model batch.
//!
//! Run `cargo run --example posterior`. Each action's integer weight is its prior times a deterministic multiplier between 64 and 192.
//! The first sample is for play. Neither the sample frequency nor the normalized weights of the queried actions give its true probability.

use arbolearn::rng::Rng;
use sampler::Plan;
use std::error::Error;

pub mod sampler;
#[cfg(all(feature = "rl", feature = "search"))]
pub mod service;

const BOUNDS: (u64, u64) = (64, 192);
const TARGET: usize = 27;

fn prior(i: usize) -> u64 {
    1 + (i % 3) as u64
}

fn score(target: usize, action: usize) -> f64 {
    1. - target.abs_diff(action) as f64 / 32.
}

fn multiplier(q: f64) -> u64 {
    (128. + 64. * q).round() as u64
}

fn main() -> Result<(), Box<dyn Error>> {
    let prior: Vec<_> = (0..64).map(prior).collect();
    let mut rng = Rng::new(9);
    let mut next = || rng.next_u64();
    let plan = Plan::draw(&prior, BOUNDS.0, BOUNDS.1, 4, &mut next)?;

    // Replace this loop with one call on the selected actions.
    let paid = plan.needs().to_vec();
    let q: Vec<_> = paid.iter().map(|&a| score(TARGET, a)).collect();
    let m: Vec<_> = q.iter().copied().map(multiplier).collect();

    let value = plan.value(&m, &q)?;
    let gain = plan.improvement(&m, &q)?;
    let redistribution = plan.redistribute(&prior, &m)?;
    let mut other = Rng::new(17);
    let (before, after) = redistribution
        .play(&mut || other.next_u64())
        .ok_or("invalid redraw")?;
    let proposals = plan.paired(&m, &mut next)?;
    let mut draws = Vec::new();
    let mut paired = 0.;
    for pair in &proposals {
        let i = pair.winner();
        paired += 0.25 * pair.gain(&q).ok_or("missing score")?;
        draws.push((
            *paid.get(i).ok_or("missing action")?,
            *q.get(i).ok_or("missing score")?,
        ));
    }
    println!(
        "Queried {} of {} actions once each",
        paid.len(),
        prior.len()
    );
    println!("Scored samples {draws:?}");
    println!("Estimated posterior mean {value:.6}");
    println!("Estimated score gain over the prior {gain:.6}, using only the pairs {paired:.6}");
    let first = proposals.first().ok_or("no pair")?;
    let mut trial = rng.clone();
    let play = first.play(&mut || trial.next_u64());
    println!(
        "Coupled posterior from {} to {}",
        paid.get(first.first()).ok_or("missing reference")?,
        paid.get(play).ok_or("missing action")?
    );
    println!("Redistributing only paid mass from {before} to {after}");
    #[cfg(all(feature = "rl", feature = "search"))]
    check_planner(&draws, value, gain, &rng)?;
    Ok(())
}

#[cfg(all(feature = "rl", feature = "search"))]
fn check_planner(
    draws: &[(usize, f64)],
    value: f64,
    gain: f64,
    expected: &Rng,
) -> Result<(), Box<dyn Error>> {
    use arbolearn::rl::control::Collector;
    use arbolearn::rl::planning::{ActionValues, Measured, Planner};
    use arbolearn::rl::{Discrete, Policy};

    let model = ActionValues::new(|state: &usize, a: usize| score(*state, a));
    let mut planner = Planner::new(Measured::new(model), 0);
    let teacher = service::Teacher {
        planner: &mut planner,
        prior: |_: &Discrete<usize, usize>, a: usize| prior(a),
        bounds: BOUNDS,
        multiplier: |_, q| multiplier(q),
    };
    let obs = Discrete::new(TARGET, (0..64).collect::<Vec<_>>());
    let mut rng = Rng::new(9);
    let mut actor = Collector::new(service::ForTraining::new(teacher));
    let decision = actor.act(&obs, &mut rng)?;
    let info = &decision.info.targets;
    let actual = info.draws.map(|s| (s.action, s.score));
    if draws != actual || value != info.training.value || gain != info.gain || *expected != rng {
        return Err("mismatched one-step policy".into());
    }
    let counts = planner.evaluator.counts();
    let weights: Vec<_> = obs.actions.iter().copied().map(prior).collect();
    let student = vec![1. / weights.len() as f64; weights.len()];
    let gradient = info.training.logit_gradient(&weights, &student)?;
    let norm = gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!(
        "Conditional probability {:.6}, estimated logit gradient norm {norm:.6}",
        decision.info.probability
    );
    println!(
        "Planner picked {} with {} initial and {} successor rows in {} successor batch",
        decision.action, counts.initial_rows, counts.recurrent_rows, counts.recurrent_batches
    );
    Ok(())
}
