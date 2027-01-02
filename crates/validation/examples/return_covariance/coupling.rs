//! Fit the same and crossed simulator/critic pairs before evaluating
//! their population laws. See docs/performance/returns/coupling-protocol.md.

use super::{Law, Risk, Vector, dot, evaluate, weights};
use crate::{
    Cost, DEPTHS, LIMIT, Mdp, Path, RUNS, Result, ReturnFit, ReturnPlan, Rng, TRAIN, Table, fitted,
    forecast, moments, references, sampling::shared_paths, tasks, values,
};
use std::{fmt::Write, num::NonZeroUsize};

const BASE: u64 = 0x6370_6c67_0000;
const HEADER: &str = concat!(
    "task,seed,tail,critic,train,truth,model_draws,label_steps,train_real,train_sim,train_leaves,",
    "deploy_real,deploy_sim,deploy_leaves,ensemble_leaves,n_step,w1,w2,w4,w8,w13,",
    "fit_bias,fit_diagonal,fit_cross,one_mse,single_mse,full_mse,ensemble_mse,",
    "one_bias,full_bias,ensemble_bias,oracle_mse,oracle_gap,change_squared,model_cross,critic_cross"
);

struct Frozen {
    plan: ReturnPlan,
    components: [f64; 3],
    count: usize,
    label_steps: usize,
    steps: usize,
    leaves: usize,
}

// The true value and the test law are unavailable to this step.
fn calibrate(paths: &[Path], critic: &Table, labels: &[(f64, usize)]) -> Result<Vec<Frozen>> {
    assert_eq!(paths.len(), labels.len());
    let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
    let cold = fit.freeze();
    let mut cost = Cost::default();
    let mut label_steps = 0;
    let mut frozen = Vec::new();
    for (i, (path, &(y, n))) in paths.iter().zip(labels).enumerate() {
        fit.observe(forecast(&cold, path, critic)?, y)?;
        cost.add(path.len(), DEPTHS.into_iter(), true);
        label_steps += n;
        let count = i + 1;
        if count == 32 || count == TRAIN {
            let plan = fit.freeze();
            frozen.push(Frozen {
                components: moments::components(&fit, &plan),
                plan,
                count,
                label_steps,
                steps: cost.steps,
                leaves: cost.leaves,
            });
        }
    }
    Ok(frozen)
}

// With the exact remaining value under the simulator, increments after
// the first real step have conditional mean zero, even for a biased model.
#[allow(clippy::indexing_slicing)] // All coordinates belong to the same fixed horizon vector.
fn check_matched(law: &Law, w: Vector, risk: &Risk) {
    let first = law.gram[0][0];
    let tol = 1e-10 * (1. + first);
    let (mut reach, mut extra) = (0., 0.);
    for (i, mass) in w.into_iter().enumerate().rev() {
        assert!((law.mean[i] - law.mean[0]).abs() <= tol);
        let second = law.gram[i][i];
        for &entry in law.gram[i].iter().skip(i) {
            assert!((entry - second).abs() <= tol);
        }
        reach += mass;
        if i > 0 {
            let increase = second - law.gram[i - 1][i - 1];
            assert!(increase >= -tol);
            extra += reach * reach * increase;
        }
    }
    assert!((risk.model + risk.critic).abs() <= tol);
    assert!((risk.mse - first - extra).abs() <= tol);
}

// Expected work counts each active live leaf and one shared prefix.
fn deployment(law: &Law, plan: &ReturnPlan, real: bool) -> Result<[f64; 3]> {
    let mut last = 1;
    let mut leaves = 0.;
    for (depth, weight) in plan.weights() {
        if weight > 0. {
            last = depth;
            leaves += *law.live.get(depth).ok_or("unknown depth")?;
        }
    }
    let suffix = law.live.iter().take(last).skip(1).sum::<f64>();
    Ok(if real {
        [1. + suffix, 0., leaves]
    } else {
        [1., suffix, leaves]
    })
}

fn trial(name: &str, task: &Mdp, truth: &Table, seed: u64) -> Result<Vec<String>> {
    let mut stream = Rng::new(seed);
    let (a, draws) = fitted(task, stream.fork())?;
    let (b, other) = fitted(task, stream.fork())?;
    assert_eq!(draws, other);
    let (va, vb) = (values(&a)?, values(&b)?);
    let labels = references(task, TRAIN, stream.fork())?;
    let [pa, pb, real] = shared_paths(task, [&a, &b, task], TRAIN, stream.fork())?;
    let mut arms = Vec::new();
    for (source, model, paths) in [("a", &a, pa), ("b", &b, pb), ("real", task, real)] {
        for (critic, table) in [("a", &va), ("b", &vb)] {
            let snapshots = calibrate(&paths, table, &labels)?;
            arms.push((source, model, critic, table, snapshots));
        }
    }

    // From here on use only frozen plans and exact integration over a
    // fresh first transition followed by the specified continuation law.
    let exact = super::at(truth, 0, task.start())?;
    let average = va
        .iter()
        .zip(&vb)
        .map(|(x, y)| x.iter().zip(y).map(|(a, b)| (a + b) * 0.5).collect())
        .collect();
    let ensemble = evaluate(task, task, truth, &average)?;
    let mut rows = Vec::new();
    for (tail, model, critic, table, snapshots) in arms {
        let real = tail == "real";
        let model_draws = if real || tail == critic {
            draws
        } else {
            2 * draws
        };
        let law = evaluate(task, model, truth, table)?;
        let oracle = law.score(&law.oracle()?);
        let one = law.gram[0][0];
        let tolerance = 1e-10 * (1. + one);
        assert!((law.live[1] - ensemble.live[1]).abs() <= tolerance);
        for sample in snapshots {
            let plan = &sample.plan;
            let w = weights(plan);
            let risk = law.score(plan);
            let n = plan.n_step().get();
            let i = DEPTHS.iter().position(|&d| d == n).ok_or("bad depth")?;
            let single = *law
                .gram
                .get(i)
                .and_then(|row| row.get(i))
                .ok_or("missing risk")?;
            assert!(oracle.mse - oracle.gap <= one.min(single).min(risk.mse) + tolerance);
            if tail == critic {
                check_matched(&law, w, &risk);
            }
            let train = sample.count;
            let observed = if real { sample.steps } else { train };
            let mut row = format!(
                "{name},{seed},{tail},{critic},{train},{exact},{model_draws},{},{observed},{},{}",
                sample.label_steps,
                sample.steps - observed,
                sample.leaves
            );
            for x in deployment(&law, plan, real)? {
                write!(row, ",{x}")?;
            }
            write!(row, ",{},{n}", 2. * ensemble.live[1])?;
            let results = [
                one,
                single,
                risk.mse,
                ensemble.gram[0][0],
                law.mean[0],
                dot(w, law.mean),
                ensemble.mean[0],
                oracle.mse,
                oracle.gap,
                risk.change_squared,
                risk.model,
                risk.critic,
            ];
            for x in w.into_iter().chain(sample.components).chain(results) {
                write!(row, ",{x}")?;
            }
            rows.push(row);
        }
    }
    assert_eq!(rows.len(), 12);
    Ok(rows)
}

pub(crate) fn run() -> Result<()> {
    println!("{HEADER}");
    for (index, (name, task, _)) in tasks()?.into_iter().enumerate() {
        let truth = values(&task)?;
        for i in 0..RUNS {
            for row in trial(name, &task, &truth, BASE + 256 * index as u64 + i)? {
                println!("{row}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::{rl::mdp::Branch, utility::Backup};

    fn coin(first: Vec<Branch>, p: f64) -> Result<Mdp> {
        Ok(Mdp::new(
            0,
            vec![
                vec![first],
                vec![vec![Branch::new(p, 2, 1.), Branch::new(1. - p, 3, -1.)]],
                vec![vec![]],
                vec![vec![]],
            ],
        )?)
    }

    fn half() -> Result<ReturnPlan> {
        let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
        let sample = moments::profile(&fit.freeze(), [-1., 1., 1., 1., 1.])?;
        fit.observe(sample, 0.)?;
        Ok(fit.freeze())
    }

    #[test]
    fn a_biased_simulator_can_correct_another_critic_but_preserves_its_own_bias() -> Result<()> {
        let first = vec![Branch::new(1., 1, 0.)];
        let task = coin(first.clone(), 0.5)?;
        let a = coin(first.clone(), 0.75)?;
        let b = coin(first, 0.)?;
        let truth = values(&task)?;
        let plan = half()?;
        // G1 = .45 with V^A and -.9 with V^B. Both see G2 = ±.9 under A.
        let same = evaluate(&task, &a, &truth, &values(&a)?)?;
        let cross = evaluate(&task, &a, &truth, &values(&b)?)?;
        check_matched(&same, weights(&plan), &same.score(&plan));
        assert!((same.gram[0][0] - 0.2025).abs() < 1e-12);
        assert!((same.score(&plan).mse - 0.354375).abs() < 1e-12);
        assert!((cross.gram[0][0] - 0.81).abs() < 1e-12);
        assert!((cross.score(&plan).mse - 0.2025).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn peeking_at_the_scored_suffix_can_fake_an_improvement() -> Result<()> {
        let first = vec![Branch::new(1., 1, 0.)];
        let task = coin(first.clone(), 0.5)?;
        let a = coin(first, 0.75)?;
        let law = evaluate(&task, &a, &values(&task)?, &values(&a)?)?;
        let mut leaked = 0.0_f64;
        for (probability, reward) in [(0.75, 1.), (0.25, -1.)] {
            let mut fit = ReturnFit::<f64>::new(NonZeroUsize::try_from(LIMIT)?);
            let path = [
                (
                    Backup {
                        reward: 0.,
                        discount: crate::GAMMA,
                    },
                    0.5,
                ),
                (
                    Backup {
                        reward,
                        discount: 0.,
                    },
                    0.,
                ),
            ];
            // Even a correct label is unsafe if we score on the training suffix.
            fit.observe(fit.freeze().edges(path)?, 0.)?;
            let plan = fit.freeze();
            leaked += probability * plan.edges(path)?.target().powi(2);
            let fresh = law.score(&plan);
            check_matched(&law, weights(&plan), &fresh);
            assert!(fresh.mse >= law.gram[0][0] - 1e-12);
        }
        assert!((leaked - 0.151875).abs() < 1e-12);
        assert!(leaked < law.gram[0][0]);
        Ok(())
    }

    #[test]
    fn costs_use_reach_probability_even_after_an_extra_discount() -> Result<()> {
        let first = vec![
            Branch::new(0.5, 2, 0.),
            Branch {
                discount: 0.125,
                ..Branch::new(0.5, 1, 1.)
            },
        ];
        let task = coin(first.clone(), 0.5)?;
        let a = coin(first.clone(), 0.75)?;
        let b = coin(first, 0.25)?;
        let plan = half()?;
        let law = evaluate(&task, &a, &values(&task)?, &values(&a)?)?;
        check_matched(&law, weights(&plan), &law.score(&plan));
        assert_eq!(deployment(&law, &plan, false)?, [1., 0.5, 0.5]);
        assert_eq!(deployment(&law, &plan, true)?, [1.5, 0., 0.5]);
        let rng = Rng::new(BASE);
        let [left, right] = shared_paths(&task, [&a, &b], 64, rng.clone())?;
        assert_eq!(shared_paths(&task, [&b, &a], 64, rng)?, [right, left]);
        Ok(())
    }

    #[test]
    fn immediate_termination_charges_one_real_step_and_no_tail_or_leaf() -> Result<()> {
        let task = Mdp::new(0, vec![vec![vec![Branch::new(1., 1, 1.)]], vec![vec![]]])?;
        for line in trial("terminal", &task, &values(&task)?, BASE)? {
            assert_eq!(line.split(',').count(), HEADER.split(',').count());
            for (key, value) in HEADER.split(',').zip(line.split(',')) {
                if key.ends_with("_mse") || key.ends_with("_sim") || key.ends_with("_leaves") {
                    assert_eq!(value.parse::<f64>()?, 0.);
                }
                if key == "deploy_real" {
                    assert_eq!(value.parse::<f64>()?, 1.);
                }
            }
        }
        Ok(())
    }
}
