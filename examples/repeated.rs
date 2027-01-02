//! Measure a noisy one-level tree against exact expected fresh rewards. Increasing the number of proposals gives the risky action more chances to get lucky.

use arbolearn::{
    rl::{
        Step,
        planning::{Generator, SampledPlanner},
    },
    rng::Rng,
    root::{Rule, TrainingTargets},
    sampled::Pooling,
};
use std::cmp::Ordering;

const TRIALS: usize = 8192;

// Each slot is an independent draw of A10, A0 or B6 with probability 1/4, 1/4 or 1/2. Without pooling any A10 wins. A also wins if all slots are A0.
fn raw_risk(n: usize) -> f64 {
    1. - 0.75_f64.powi(n as i32) + 0.25_f64.powi(n as i32)
}

// Condition on the number k of proposals for A. The number of high payoffs given k and the final count k itself are both fair binomials. Compute every needed row with Pascal's recurrence.
fn pooled_risk(n: usize) -> f64 {
    let mut pmf = vec![1.];
    let mut win = vec![0.];
    for k in 1..=n {
        pmf.push(0.);
        let mut prior = 0.;
        for mass in &mut pmf {
            let current = *mass;
            *mass = 0.5 * (prior + current);
            prior = current;
        }
        win.push(if k == n {
            1.
        } else {
            pmf.iter()
                .enumerate()
                .map(|(j, &p)| match (5 * j).cmp(&(3 * k)) {
                    Ordering::Greater => p,
                    Ordering::Equal => 0.5 * p,
                    Ordering::Less => 0.,
                })
                .sum()
        });
    }
    pmf.iter().zip(&win).map(|(p, w)| p * w).sum()
}

// This is the value of playing the policy on a new transition. The risky action has mean 5, the safe action always pays 6.
fn fresh(target: &TrainingTargets<bool>) -> Result<f64, arbolearn::root::Error> {
    target.evaluate(|&risky| if risky { 5. } else { 6. })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proposal = Generator::new(|_: &(), rng| rng.open01() < 0.5, |_| 0.);
    let step = |_: &(), &risky: &bool, rng: &mut Rng| {
        let reward = if risky {
            10. * f64::from(rng.open01() < 0.5)
        } else {
            6.
        };
        Ok::<_, std::convert::Infallible>(Step::terminal((), reward))
    };
    let mut rng = Rng::new(4097);
    let roots = (0..TRIALS)
        .map(|_| (rng.next_u64(), &()))
        .collect::<Vec<_>>();
    println!("{TRIALS} shared seeds. A pays 0 or 10, B pays 6. Scoring uses a fresh draw.");
    println!("budget | raw label, fresh, exact | pooled label, fresh, exact");
    for n in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let mut planner = SampledPlanner::sweep(step, proposal, n as u32);
        let mut total = [0.; 4];
        for batch in roots.chunks(64) {
            for out in planner.search(batch)? {
                let raw = out.targets_with(Rule::GREEDY)?;
                let grouped = out
                    .pooled_by(Pooling::Merge, |a| a)?
                    .targets_with(Rule::GREEDY)?;
                total[0] += raw.value.ok_or("empty root")?;
                total[1] += fresh(&raw)?;
                total[2] += grouped.value.ok_or("empty root")?;
                total[3] += fresh(&grouped)?;
            }
        }
        let [raw, play, pooled, after] = total.map(|s| s / TRIALS as f64);
        let exact = 6. - raw_risk(n);
        let expected = 6. - pooled_risk(n);
        println!("{n:>6} | {raw:>8.4} {play:.4} {exact:.4} | {pooled:.4} {after:.4} {expected:.4}");
        if (play - exact).abs() > 0.025 || (after - expected).abs() > 0.025 {
            return Err("observed choices deviate from the exact distribution".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_probabilities_include_missing_actions_and_ties() {
        for (n, p) in [(1, 0.5), (2, 0.5), (4, 13. / 32.), (8, 1481. / 4096.)] {
            assert_eq!(pooled_risk(n), p);
        }
        assert!(pooled_risk(512) < 0.002);
        assert!(raw_risk(512) > 0.999);
    }
}
