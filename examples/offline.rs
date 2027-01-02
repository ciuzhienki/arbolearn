//! Search an estimated bandit and score deployment under the true rewards.
//! Enumerate the offline data so the change with budget has no sampling noise.

use arbolearn::rl::{
    Discrete, End, Policy, Step, Transition,
    mdp::Empirical,
    planning::{FiniteModel, Planner},
};
use arbolearn::rng::Rng;
use arbolearn::root::guard_policy;
use arbolearn::search::Noise;
use arbolearn_validation::BoundedMean;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const BASELINE: [[f64; 3]; 2] = [[0.65, 0.34, 0.01], [0.; 3]];
const BUDGETS: [u32; 7] = [0, 1, 2, 4, 16, 64, 256];

// The first two options have known deterministic payoffs. The third
// yields one with probability p and zero otherwise. Only its sample
// mean is visible to the planner.
fn fitted(samples: usize, successes: usize) -> Result<Empirical> {
    let mut data = Empirical::new(2, 3)?;
    let mut observe = |action, reward| {
        data.observe(&Transition {
            observation: Discrete::new(0, [0, 1, 2]),
            action,
            info: (),
            next: Step {
                observation: Discrete::new(1, []),
                reward,
                discount: 0.,
                end: End::Terminated,
            },
        })
    };
    for _ in 0..128 {
        observe(0, 0.6)?;
        observe(1, 0.8)?;
    }
    for i in 0..samples {
        observe(2, f64::from(i < successes))?;
    }
    Ok(data)
}

// Probability of each possible data set, grouped by sufficient statistic.
fn binomial(samples: usize, p: f64) -> Vec<f64> {
    let mut mass = vec![1.];
    for _ in 0..samples {
        let mut next = vec![0.; mass.len() + 1];
        for (v, &w) in next.iter_mut().zip(&mass) {
            *v += w * (1. - p);
        }
        for (v, w) in next.iter_mut().skip(1).zip(mass) {
            *v += w * p;
        }
        mass = next;
    }
    mass
}

#[derive(Clone, Copy, Default)]
struct Score {
    recommendation: f64,
    policy: f64,
    rare: f64,
    guards: [Protection; 3],
}

#[derive(Clone, Copy, Default)]
struct Protection {
    value: f64,
    drop_probability: f64,
}

// Compare three procedures on identical data. Only the third is designed
// for a stopping time chosen while observing the unknown arm.
fn intervals(n: usize, wins: usize) -> Result<[(f64, f64); 3]> {
    let estimate = wins as f64 / n as f64;
    let radius = (40_f64.ln() / (2. * n as f64)).sqrt();
    let mut data = BoundedMean::new(0. ..=1., 0.05)?;
    data.observe_n(0., (n - wins) as u64)?;
    data.observe_n(1., wins as u64)?;
    Ok([
        ((estimate - radius).max(0.), (estimate + radius).min(1.)),
        data.fixed(),
        data.anytime(),
    ])
}

fn evaluate(samples: usize, p: f64, minimum: u64, merge: bool) -> Result<[Score; BUDGETS.len()]> {
    let mut stats = [Score::default(); BUDGETS.len()];
    let value = |row: &[f64]| {
        row.iter()
            .zip([0.6, 0.8, p])
            .map(|(x, q)| x * q)
            .sum::<f64>()
    };
    for (wins, w) in binomial(samples, p).into_iter().enumerate() {
        let plan = fitted(samples, wins)?.baseline_model(0, &BASELINE, minimum)?;
        let priors = plan.conditional_baseline();
        let reduced = merge.then(|| plan.model().coalesced());
        let model = FiniteModel::with_policy(
            reduced.as_ref().unwrap_or(plan.model()),
            1.,
            &[0., 0.],
            &priors,
        )?;
        let obs = Discrete::new(0, plan.model().legal(0).ok_or("missing decision")?);
        let mut paths = intervals(samples, wins)?
            .map(|bound| ([(0.6, 0.6), (0.8, 0.8), bound], BASELINE[0].to_vec(), false));
        for (out, budget) in stats.iter_mut().zip(BUDGETS) {
            let mut planner = Planner::new(&model, budget);
            planner.spec.noise = Noise::Zero;
            let decision = planner.recurrent().act(&obs, &mut Rng::new(42))?;
            // The recommendation and the improved distribution can differ.
            // Both refer to the free mass, even in the single-choice case.
            let chosen = plan.expand_choice(0, Some(decision.action))?;
            let distribution = plan.expand_targets(0, &decision.info)?;
            // Protect the last accepted recommendation. The guard receives
            // only the confidence interval. The true p is used for scoring.
            for (score, (bounds, previous, dropped)) in out.guards.iter_mut().zip(&mut paths) {
                let guarded = guard_policy(previous, &chosen, bounds)?;
                *dropped |= value(&guarded) + 1e-12 < value(previous);
                score.drop_probability += w * f64::from(*dropped);
                score.value += w * value(&guarded);
                *previous = guarded;
            }
            out.recommendation += w * value(&chosen);
            out.policy += w * value(&distribution);
            out.rare += w * distribution.last().ok_or("missing slot")?;
        }
    }
    Ok(stats)
}

fn main() -> Result {
    for p in [0.25, 0.95] {
        for samples in [1, 4, 32, 128] {
            for (minimum, merge) in [(0, false), (8, false), (8, true), (0, true)] {
                let scores = evaluate(samples, p, minimum, merge)?;
                for (budget, s) in BUDGETS.into_iter().zip(scores) {
                    print!(
                        "p={p} samples={samples} minimum={minimum} merged={merge} visits={budget} recommended={:.6} policy={:.12} rare={:.12}",
                        s.recommendation, s.policy, s.rare
                    );
                    for (method, guard) in
                        ["hoeffding", "fixed", "anytime"].into_iter().zip(s.guards)
                    {
                        print!(
                            " {method}={:.9} {method}_drop={:.3e}",
                            guard.value, guard.drop_probability
                        );
                    }
                    println!();
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_model_visits_can_exploit_one_lucky_observation() -> Result {
        let plain = evaluate(1, 0.25, 0, true)?;
        let guarded = evaluate(1, 0.25, 8, true)?;
        let early = BUDGETS.iter().position(|&n| n == 2).unwrap();
        let last = BUDGETS.len() - 1;
        assert!((plain[early].recommendation - 0.8).abs() < 1e-12);
        // A lucky third arm wins 1/4 of the data sets at high budget.
        assert!((plain[last].recommendation - (0.75 * 0.8 + 0.25 * 0.25)).abs() < 1e-12);
        // The first two options may share 99% of the probability.
        assert!((guarded[last].recommendation - (0.99 * 0.8 + 0.01 * 0.25)).abs() < 1e-12);
        assert!(guarded.iter().all(|s| (s.rare - 0.01).abs() < 1e-12));
        let raw = evaluate(1, 0.25, 8, false)?;
        assert!(guarded[early].recommendation > raw[early].recommendation);
        assert!((guarded[early].recommendation - guarded[last].recommendation).abs() < 1e-12);
        // FiniteModel scales priors by their maximum and narrows them
        // to f32. Test the projection itself at f64 accuracy separately.
        for actual in [plain[0].policy, guarded[0].policy] {
            assert!(
                (actual - 0.6645).abs() < f64::from(f32::EPSILON),
                "{actual}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_same_constraint_delays_discovery_of_a_better_arm() -> Result {
        let plain = evaluate(1, 0.95, 0, true)?;
        let guarded = evaluate(1, 0.95, 8, true)?;
        let last = BUDGETS.len() - 1;
        assert!(guarded[last].recommendation < plain[last].recommendation);
        let well_observed = evaluate(32, 0.95, 8, true)?;
        assert!(well_observed[last].recommendation > 0.94);
        Ok(())
    }

    #[test]
    fn confidence_uses_real_samples_and_covers_the_whole_budget_path() -> Result {
        for p in [0.25, 0.95] {
            let little = evaluate(1, p, 0, true)?;
            for row in &little[2..] {
                for guard in &row.guards {
                    assert!((guard.value - 0.8).abs() < 1e-12);
                    assert_eq!(guard.drop_probability, 0.);
                }
            }
        }
        let enough = evaluate(128, 0.95, 0, true)?;
        let [simple, fixed, anytime] = enough[BUDGETS.len() - 1].guards;
        assert!(simple.value > 0.92);
        assert!(fixed.value > simple.value);
        assert!(anytime.value > 0.90);
        for n in [1, 4, 32, 128] {
            for p in [0.25, 0.8, 0.95] {
                let path = evaluate(n, p, 0, true)?;
                for guard in &path[BUDGETS.len() - 1].guards {
                    assert!(guard.drop_probability <= 0.05);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sufficient_statistics_have_the_correct_probability_and_mean() {
        for n in [1, 4, 32] {
            for p in [0., 0.25, 0.95, 1.] {
                let masses = binomial(n, p);
                assert!((masses.iter().sum::<f64>() - 1.).abs() < 1e-12);
                let mean = masses
                    .into_iter()
                    .enumerate()
                    .map(|(k, w)| w * k as f64)
                    .sum::<f64>()
                    / n as f64;
                assert!((mean - p).abs() < 1e-12);
            }
        }
    }
}
