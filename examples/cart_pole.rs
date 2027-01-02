//! Balance a pole with a four-parameter policy. The optimizer sees only trial scores.
//! Task conventions follow <https://gymnasium.farama.org/environments/classic_control/cart_pole/>.

use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
use arbolearn::rl::{Decision, Discrete, EvalError, evaluate};
use arbolearn::rng::Rng;
use arbolearn_envs::{CartPole, Error};
use std::convert::Infallible;

fn score(weights: &[f64], seed: u64, trials: usize) -> Result<f64, EvalError<Error, Infallible>> {
    let mut policy = |obs: &Discrete<[f32; 4], usize>, _: &mut Rng| {
        let signal = obs
            .state
            .iter()
            .zip(weights)
            .map(|(&x, w)| f64::from(x) * w)
            .sum::<f64>();
        Ok(Decision::new(usize::from(signal > 0.0)))
    };
    Ok(evaluate(
        CartPole::default(),
        &mut policy,
        seed,
        trials,
        CartPole::LIMIT,
    )?
    .mean_reward())
}

fn experiment(seed: u64) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let mut search = CrossEntropy::new(
        [0.0; 4],
        1.0,
        CemConfig {
            population: 64,
            elite: 8,
            floor: 0.01,
        },
        seed,
    )?;
    let before = score(search.center(), 1043, 100)?;
    for _ in 0..10 {
        search.step(|params, starts| score(params, starts, 6))?;
    }
    let after = score(search.center(), 1043, 100)?;
    let limit = CartPole::LIMIT;
    println!(
        "Seed {seed}, mean of 100 fresh trials with a {limit}-step cap, {before:.2} before and {after:.2} after training."
    );
    Ok((before, after))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    experiment(41)?;
    Ok(())
}

#[test]
fn linear_policies_balance_on_new_starts() -> Result<(), Box<dyn std::error::Error>> {
    for seed in [41, 128, 257] {
        let (before, after) = experiment(seed)?;
        assert!(before < 15.0 && after >= 475.0, "{seed} {before} {after}");
    }
    Ok(())
}
