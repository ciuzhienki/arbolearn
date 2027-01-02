//! Cross the critic used to allocate visits with the critic read on the resulting tree.
//! See docs/performance/budget/leaf-cross/protocol.md.

use super::{
    CAP, FiniteModel, Frozen, GAMMA, Mdp, Measured, PolicyScores, Result, SMALL, Task,
    calibrated_priors, moves, panels, sample, search, tasks,
};
use arbolearn::model::ActionBreakdown;
use std::fmt::Write;

pub(super) const EPS: f64 = 1e-9;
type Row = ActionBreakdown<usize>;

// Compare with the global maximum, independent of which action was expanded first.
pub(super) fn best(rows: &[Row], value: impl Fn(&Row) -> f64) -> Result<usize> {
    best_by(rows.iter().map(|r| (r.action, value(r))))
}

pub(super) fn best_by(rows: impl Iterator<Item = (usize, f64)> + Clone) -> Result<usize> {
    let peak = rows
        .clone()
        .map(|(_, v)| v)
        .fold(f64::NEG_INFINITY, f64::max);
    rows.filter(|&(_, v)| peak - v <= EPS)
        .map(|(a, _)| a)
        .min()
        .ok_or_else(|| "no visited action".into())
}

#[derive(Default)]
struct Checks {
    visited: usize,
    identity: f64,
    chain: f64,
}

impl Checks {
    fn read(
        &mut self,
        task: Task,
        shared: bool,
        same: &[Row],
        cross: &[Row],
    ) -> Result<[usize; 4]> {
        assert_eq!(same.len(), cross.len());
        self.visited += same.len();
        for (s, x) in same.iter().zip(cross) {
            assert_eq!((s.action, s.visits, s.q), (x.action, x.visits, x.q));
            assert!(s.visits > 0);
            let actual = if shared { s } else { x };
            let qs = s.with_reference_values();
            let qx = x.with_reference_values();
            assert!(qs.is_finite() && qx.is_finite());
            self.identity = self
                .identity
                .max(s.max_residual)
                .max(x.max_residual)
                .max((actual.q - actual.with_reference_values()).abs());
            if task == Task::Contracts {
                let n = s.visits as f64;
                let w = (1. - GAMMA.powf(n)) / ((1. - GAMMA) * n);
                let expected = s.reference + w * (x.reference - s.reference);
                self.chain = self
                    .chain
                    .max((qs - s.reference).abs())
                    .max((qx - expected).abs());
            }
        }
        if self.identity > EPS || self.chain > EPS {
            return Err("fixed-tree prediction replay failed".into());
        }
        let picks = [
            best(same, Row::with_reference_values)?,
            best(cross, Row::with_reference_values)?,
            best(same, |row| row.reference)?,
            best(cross, |row| row.reference)?,
        ];
        if task == Task::Contracts {
            let [s, _, one_s, _] = picks;
            assert_eq!(s, one_s);
        }
        Ok(picks)
    }
}

struct Run {
    alloc: char,
    budget: u32,
    checks: Checks,
    policies: [Frozen; 5],
}

fn direction(
    task: Task,
    dynamics: &Mdp,
    [own, other]: [&[f64]; 2],
    priors: &[Vec<f64>],
) -> Result<Vec<Run>> {
    // Use D's outcome indices for both explanations, including its chance afterstates.
    let same = FiniteModel::with_policy(dynamics, GAMMA, own, priors)?;
    let cross = FiniteModel::with_policy(dynamics, GAMMA, other, priors)?;
    let mut runs = Vec::with_capacity(4);
    for (alloc, reference) in [('s', &same), ('x', &cross)] {
        let mut model = Measured::new(reference.clone());
        for budget in [SMALL, CAP] {
            let mut checks = Checks::default();
            let mut decisions = Vec::new();
            let play = search(dynamics, &mut model, budget, |state, _, tree| {
                let outcome = tree.outcome();
                let picks = checks.read(
                    task,
                    alloc == 's',
                    &same.explain(state, &outcome)?,
                    &cross.explain(state, &outcome)?,
                )?;
                decisions.push((state, picks));
                Ok(())
            })?;
            assert_eq!(play.work.initial_rows, decisions.len());
            assert!(play.work.recurrent_rows >= checks.visited);
            // Keep the forced actions and terminals. Only play incurred inference work.
            let mut reads: [Frozen; 4] = std::array::from_fn(|_| Frozen {
                policy: play.policy.clone(),
                work: Default::default(),
            });
            for (state, picks) in decisions {
                for (read, action) in reads.iter_mut().zip(picks) {
                    *read.policy.get_mut(state).ok_or("missing decision")? = Some(action);
                }
            }
            let [s, x, one_s, one_x] = reads;
            runs.push(Run {
                alloc,
                budget,
                checks,
                policies: [play, s, x, one_s, one_x],
            });
        }
    }
    Ok(runs)
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let ma = scenario.model(&a)?;
    let mb = scenario.model(&b)?;
    let pooled = scenario.model(&a.pooled(&b))?;
    let priors = calibrated_priors(&pooled, &tasks::solve(&pooled)?, trust)?;
    let ca = tasks::solve(&ma)?;
    let cb = tasks::solve(&mb)?;
    let left = direction(task, &ma, [&ca, &cb], &priors)?;
    let right = direction(task, &mb, [&cb, &ca], &priors)?;
    let mut scores = PolicyScores::new(&scenario.task);
    for (model, runs) in [('A', &left), ('B', &right)] {
        for run in runs {
            let [play, ..] = &run.policies;
            let mut line = format!(
                "{panel},{task:?},{seed},{model},{},{},{trust},{},{},{},{},{},{},{}",
                run.alloc,
                run.budget,
                a.draws,
                b.draws,
                play.work.initial_rows,
                play.work.recurrent_rows,
                run.checks.visited,
                run.checks.identity,
                run.checks.chain,
            );
            for frozen in &run.policies {
                write!(line, ",{},{}", scores.get(frozen)?, moves(&frozen.policy)?)?;
            }
            println!("{line}");
        }
    }
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(concat!(
        "panel,task,seed,model,alloc,budget,trust,draws_a,draws_b,roots,rows,visited,",
        "identity_error,chain_error,play_j,play_moves,s_j,s_moves,x_j,x_moves,",
        "one_s_j,one_s_moves,one_x_j,one_x_moves"
    ));
    panels(9300, record)
}

#[cfg(test)]
mod tests {
    use super::super::{audit, freeze};
    use super::*;
    use arbolearn::rl::mdp::Branch;

    #[test]
    fn swapping_an_afterstate_includes_its_unvisited_outcomes() -> Result<()> {
        let task = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(0.25, 1, 0.), Branch::new(0.75, 2, 0.)],
                    vec![Branch::new(1., 1, 0.)],
                ],
                vec![vec![Branch::new(1., 1, 0.)], vec![]],
                vec![vec![Branch::new(1., 2, 0.)], vec![]],
            ],
        )?;
        let mut model = Measured::new(FiniteModel::new(&task, GAMMA, Some(&[0., 2., 0.]))?);
        let other = FiniteModel::new(&task, GAMMA, Some(&[0., 0., 2.]))?;
        let mut tree = audit::begin(&mut model, 0, 2, audit::schedule(2), None)?;
        audit::advance(&mut tree, &mut model, 2)?;
        let out = tree.outcome();
        let s = model.inner.explain(0, &out)?;
        let x = other.explain(0, &out)?;
        let chance = x
            .iter()
            .find(|row| row.action == 0)
            .ok_or("missing chance")?;
        assert_eq!(chance.visits, 1);
        assert!((chance.q - 0.5 * GAMMA).abs() < EPS);
        assert!((chance.with_reference_values() - 1.5 * GAMMA).abs() < EPS);
        assert_eq!(
            Checks::default().read(Task::Lake, true, &s, &x)?,
            [1, 0, 1, 0]
        );
        assert_eq!(model.counts().recurrent_rows, 2);
        Ok(())
    }

    #[test]
    fn crossed_inspection_preserves_both_searches_and_their_work() -> Result<()> {
        for task in [Task::Lake, Task::Cliff, Task::Contracts] {
            let (scenario, a, b) = sample(task, 540028)?;
            let model = scenario.model(&a)?;
            let own = tasks::solve(&model)?;
            let other = tasks::solve(&scenario.model(&b)?)?;
            let priors = calibrated_priors(&model, &other, 1.)?;
            let base = freeze(&model, &own, &priors)?;
            let crossed = freeze(&model, &other, &priors)?;
            let runs = direction(task, &model, [&own, &other], &priors)?;
            assert_eq!(runs.len(), 4);
            for (run, expected) in runs.iter().zip(base.into_iter().chain(crossed)) {
                let [play, s, x, one_s, one_x] = &run.policies;
                assert_eq!(*play, expected);
                assert!(run.checks.visited >= play.work.initial_rows);
                for frozen in [s, x, one_s, one_x] {
                    assert_eq!(frozen.work, Default::default());
                    assert!(frozen.score(&scenario.task)?.is_finite());
                }
            }
        }
        Ok(())
    }
}
