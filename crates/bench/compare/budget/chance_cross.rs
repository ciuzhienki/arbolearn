//! Reprice chance outcomes on the original visits, then rerun search.
//! See docs/performance/budget/chance-cross/protocol.md.

use super::{
    CAP, FiniteModel, Frozen, GAMMA, Mdp, Measured, PolicyScores, Result, SMALL, Task,
    calibrated_priors,
    leaf_cross::{EPS, best},
    moves, panels, sample, search, tasks,
};
use arbolearn::model::ActionBreakdown;
use std::fmt::Write;

struct Read {
    play: Frozen,
    q: Frozen,
    fixed: Frozen,
    leader: Frozen,
    dropped: usize,
    visited: usize,
    error: f64,
    chance: f64,
}

// These fresh searches have no retained or pending visits, proofs or exclusions.
// The chosen action must have completed as many visits as the busiest edge.
fn leader(rows: &[ActionBreakdown<usize>], played: usize, q: usize) -> Result<(usize, bool)> {
    let max = rows.iter().map(|r| r.visits).max().ok_or("no visits")?;
    let eligible = |a| rows.iter().any(|r| r.visits == max && r.action == a);
    if !eligible(played) {
        return Err("recommendation outside visit leaders".into());
    }
    let pick = best(rows, |r| {
        if r.visits == max {
            r.q
        } else {
            f64::NEG_INFINITY
        }
    })?;
    Ok((pick, !eligible(q)))
}

fn read(dynamics: &Mdp, reference: &FiniteModel, budget: u32) -> Result<Read> {
    let mut model = Measured::new(reference.clone());
    let mut picks = Vec::new();
    let mut visited = 0;
    let mut dropped = 0;
    let (mut error, mut chance) = (0_f64, 0_f64);
    let play = search(dynamics, &mut model, budget, |state, played, tree| {
        let rows = reference.explain(state, &tree.outcome())?;
        visited += rows.len();
        for row in &rows {
            error = error.max(row.max_residual).max(row.predictions.abs());
            chance = chance.max(row.chance.abs());
        }
        // u_i - z is the deviation at each chance edge when the reference
        // uses the same critic. Its weighted sum is exactly the term to remove.
        let q = best(&rows, |r| r.q)?;
        let fixed = best(&rows, |r| r.q - r.chance)?;
        let (top, removed) = leader(&rows, played, q)?;
        dropped += usize::from(removed);
        picks.push((state, [q, fixed, top]));
        Ok(())
    })?;
    assert!(error <= EPS && play.work.initial_rows == picks.len());
    let mut reads: [Frozen; 3] = std::array::from_fn(|_| Frozen {
        policy: play.policy.clone(),
        work: Default::default(),
    });
    for (state, actions) in picks {
        for (policy, action) in reads.iter_mut().zip(actions) {
            *policy.policy.get_mut(state).ok_or("missing state")? = Some(action);
        }
    }
    let [q, fixed, leader] = reads;
    Ok(Read {
        play,
        q,
        fixed,
        leader,
        dropped,
        visited,
        error,
        chance,
    })
}

fn record(panel: u64, task: Task, seed: u64, trust: f64, leaders: bool) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let dynamics = scenario.model(&a)?;
    let critic = tasks::solve(&scenario.model(&b)?)?;
    let pool = scenario.model(&a.pooled(&b))?;
    let priors = calibrated_priors(&pool, &tasks::solve(&pool)?, trust)?;
    let raw = FiniteModel::with_policy(&dynamics, GAMMA, &critic, &priors)?;
    let slots: usize = raw
        .nodes()
        .iter()
        .filter(|n| n.chance)
        .map(|n| n.edges.len())
        .sum();
    let centered = raw.clone().center_chance()?;
    let pair =
        |n| -> Result<_> { Ok((n, read(&dynamics, &raw, n)?, read(&dynamics, &centered, n)?)) };
    let runs = [pair(SMALL)?, pair(CAP)?];
    let mut scores = PolicyScores::new(&scenario.task);
    for (budget, before, after) in &runs {
        assert!(after.chance <= EPS);
        assert_eq!(before.play.work.initial_rows, after.play.work.initial_rows);
        if task == Task::Contracts {
            assert_eq!(slots, 0);
            assert_eq!(before.chance, 0.);
            assert_eq!(before.play, after.play);
            assert_eq!(before.visited, after.visited);
            assert_eq!(before.q, before.fixed);
            assert_eq!(before.q, after.q);
            assert_eq!(before.leader, after.leader);
            assert_eq!(before.dropped, after.dropped);
        }
        let mut line = format!(
            "{panel},{task:?},{seed},{budget},{trust},{},{},{slots},{},{},{},{},{},{},{},{}",
            a.draws,
            b.draws,
            before.play.work.initial_rows,
            before.play.work.recurrent_rows,
            after.play.work.recurrent_rows,
            before.visited,
            after.visited,
            before.error.max(after.error),
            before.chance,
            after.chance
        );
        for policy in [
            &before.play,
            &before.q,
            &before.fixed,
            &after.q,
            &after.play,
        ] {
            write!(line, ",{},{}", scores.get(policy)?, moves(&policy.policy)?)?;
        }
        if leaders {
            for run in [before, after] {
                write!(
                    line,
                    ",{},{},{}",
                    run.dropped,
                    scores.get(&run.leader)?,
                    moves(&run.leader.policy)?
                )?;
            }
        }
        println!("{line}");
    }
    Ok(())
}

pub(crate) fn experiment(leaders: bool) -> Result<()> {
    let header = concat!(
        "panel,task,seed,budget,trust,draws_a,draws_b,slots,roots,rows,new_rows,",
        "visited,new_visited,error,chance,new_chance,play_j,play_moves,q_j,q_moves,",
        "fixed_j,fixed_moves,new_q_j,new_q_moves,new_play_j,new_play_moves"
    );
    let extra = if leaders {
        ",dropped,leader_j,leader_moves,new_dropped,new_leader_j,new_leader_moves"
    } else {
        ""
    };
    println!("{header}{extra}");
    panels(9400, |panel, task, seed, trust| {
        record(panel, task, seed, trust, leaders)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::mdp::Branch;

    #[test]
    fn repricing_restores_a_partly_covered_lottery() -> Result<()> {
        let task = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(0.75, 1, -1.), Branch::new(0.25, 1, 11.)],
                    vec![Branch::new(1., 1, 1.)],
                ],
                vec![vec![], vec![]],
            ],
        )?;
        let model = FiniteModel::new(&task, GAMMA, None)?;
        let before = read(&task, &model, 4)?;
        let after = read(&task, &model.center_chance()?, 4)?;
        assert_eq!(before.chance, 1.5);
        assert_eq!(after.chance, 0.);
        assert_eq!(before.q.policy, [Some(1), None]);
        assert_eq!(before.fixed.policy, [Some(0), None]);
        assert_eq!(before.fixed, after.q);
        Ok(())
    }

    #[test]
    fn no_repricing_on_a_forced_chain() -> Result<()> {
        record(540, Task::Contracts, 540_123, 1., true)
    }

    #[test]
    fn count_filter_can_remove_a_high_peak_without_removing_the_old_choice() -> Result<()> {
        let row = |action, visits, q| ActionBreakdown {
            action,
            visits,
            q,
            reference: q,
            predictions: 0.,
            choices: 0.,
            chance: 0.,
            greedy: q,
            max_residual: 0.,
        };
        let mut rows = [row(2, 1, 0.), row(1, 3, -0.75 * EPS), row(0, 3, -1.5 * EPS)];
        let q = best(&rows, |r| r.q)?;
        assert_eq!(q, 1);
        assert_eq!(leader(&rows, 1, q)?, (0, false));
        rows[0].q = 1.;
        assert_eq!(leader(&rows, 1, 2)?, (0, true));
        assert!(leader(&rows, 2, 2).is_err());
        Ok(())
    }
}
