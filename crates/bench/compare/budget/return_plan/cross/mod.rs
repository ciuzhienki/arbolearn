//! Cross visit allocation with the rewards and discounts read on a frozen tree.

use super::super::{
    leaf_cross::{EPS, best_by},
    score,
};
use super::{
    CAP, Control, Fit, Frozen, GAMMA, Learned, Ordinary, Result, ReturnPlan, TASKS, Task, Trial,
    moves, weights,
};
use arbolearn::root::Rule;

type Policy = Vec<Option<usize>>;

struct Replay {
    played: Frozen,
    greedy: [Policy; 2],
    visited: usize,
    error: f64,
}

fn replay(search: &Control, plan: &ReturnPlan, learned: bool, pilot: &Frozen) -> Result<Replay> {
    let mut greedy = [pilot.policy.clone(), pilot.policy.clone()];
    let mut visited = 0;
    let mut error = 0_f64;
    let played = search.inspect(learned.then_some(plan), |state, model, out| {
        let rows = out.try_replay_backups(&(state, 0), |&path, edge| {
            let kind = edge.child.ok_or(arbolearn::root::Error::NoDecision)?.kind();
            let (next, raw) = Ordinary.advance(model, path, edge.action, kind);
            let (other, mixed) = Learned(plan).advance(model, path, edge.action, kind);
            assert_eq!(next, other);
            let pair = [raw, mixed];
            assert_eq!(edge.backup(), Some(pair[usize::from(learned)]));
            Ok::<_, arbolearn::root::Error>((next, pair))
        })?;
        assert_eq!(rows.len(), model.nodes()[state].edges.len());
        visited += rows.len();
        for row in &rows {
            let edge = out
                .root_node()
                .edge(row.action)
                .ok_or("missing root action")?;
            assert_eq!(row.visits, edge.visits);
            let q = edge.value().ok_or("missing search value")?;
            let delta = (row.value[usize::from(learned)] - q).abs();
            assert!(
                delta <= EPS,
                "state {state} action {} residual {delta}",
                row.action
            );
            error = error.max(delta);
        }
        for (i, policy) in greedy.iter_mut().enumerate() {
            policy[state] = Some(best_by(rows.iter().map(|row| (row.action, row.value[i])))?);
        }
        Ok(())
    })?;
    if !learned {
        assert_eq!(played, *pilot);
    }
    Ok(Replay {
        played,
        greedy,
        visited,
        error,
    })
}

// Compare a policy with every fitted chance outcome to the empirical visit policy.
// Both lookahead variants provide a Q row. Break ties exactly as for the replay.
fn expand(fit: &Fit, depth: usize, plan: Option<&ReturnPlan>) -> Result<Policy> {
    let model = &fit.fitted;
    let leaf = Some(fit.critic.as_slice());
    let policy = match plan {
        Some(plan) => model.lookahead_with_plan(GAMMA, depth, Rule::GREEDY, leaf, plan)?,
        None => model.lookahead(GAMMA, depth, Rule::GREEDY, leaf)?,
    };
    (0..model.states())
        .map(|s| {
            if model.legal(s).ok_or("missing state")?.is_empty() {
                return Ok(None);
            }
            Ok(Some(best_by(policy.source.at(s)?.values.into_iter())?))
        })
        .collect()
}

fn record(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let Trial {
        truth,
        fit,
        search,
        pilot,
        trained,
        draws,
    } = Trial::new(task, seed, trust)?;
    let plan = &trained.plan;
    let a_search = replay(&search, plan, false, &pilot)?;
    let m_search = replay(&search, plan, true, &pilot)?;
    let da = expand(&fit, CAP as usize, None)?;
    let dm = expand(&fit, CAP as usize, Some(plan))?;
    assert_eq!(a_search.visited, m_search.visited);

    if smoke {
        let ([_, ordinary], _) = search.search(Ordinary, true)?;
        let ([_, mixed], _) = search.search(Learned(plan), true)?;
        assert_eq!(ordinary, a_search.played);
        assert_eq!(mixed, m_search.played);
        let first =
            arbolearn::rl::returns::ReturnFit::<f64>::new(std::num::NonZeroUsize::MIN).freeze();
        assert_eq!(
            expand(&fit, CAP as usize, Some(&first))?,
            expand(&fit, 1, None)?
        );
    }
    let [aa, am] = &a_search.greedy;
    let [ma, mm] = &m_search.greedy;
    let policies = [
        &a_search.played.policy,
        &m_search.played.policy,
        aa,
        am,
        ma,
        mm,
        &da,
        &dm,
    ];
    let mut scores = Vec::new();
    let mut actions = Vec::new();
    for policy in policies {
        scores.push(score(&truth, policy)?);
        actions.push(moves(policy)?);
    }
    if smoke {
        if task == Task::Cliff && matches!(seed, 31_835_145 | 31_844_052) {
            let direct = ((scores[3] - scores[2]) + (scores[5] - scores[4])) / 2.;
            let play = (scores[1] - scores[5]) - (scores[0] - scores[2]);
            assert!(scores[1] - scores[0] < -1.);
            if seed == 31_835_145 {
                assert!(direct > 0. && play < -1.);
            } else {
                assert!(direct < -1. && play.abs() < 0.1);
                assert!(scores[7] - scores[6] > 1.);
            }
        }
        return Ok(());
    }
    println!(
        "cross,{task:?},{seed},{trust},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        draws,
        pilot.work.initial_rows,
        trained.work.paths,
        trained.work.transitions,
        pilot.work.recurrent_rows,
        a_search.played.work.recurrent_rows,
        m_search.played.work.recurrent_rows,
        a_search.visited,
        m_search.visited,
        a_search.error,
        m_search.error,
        weights(plan),
        super::fields(scores.into_iter()),
        actions.join(","),
    );
    Ok(())
}

fn panel(first: u64) -> Result<()> {
    println!(concat!(
        "\ncross,task,seed,trust,draws,roots,paths,transitions,pilot_rows,a_rows,m_rows,",
        "visited_a,visited_m,error_a,error_m,s1,s2,s4,s8,s16,s32,s64,s128,",
        "PA,PM,AA,AM,MA,MM,DA,DM,pPA,pPM,pAA,pAM,pMA,pMM,pDA,pDM"
    ));
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in first..first + 256 {
            record(task, seed, trust, false).map_err(|e| format!("{task:?} seed {seed}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn replay_matches_recurrent_search_and_exact_endpoint() -> Result<()> {
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in [6072, 31_835_145, 31_844_052] {
            record(task, seed, trust, true)?;
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn description() -> Result<()> {
    panel(31_834_000)
}

#[test]
#[ignore]
fn confirmation() -> Result<()> {
    panel(31_835_000)
}

#[test]
#[ignore]
fn fresh_a() -> Result<()> {
    panel(31_843_000)
}

#[test]
#[ignore]
fn fresh_b() -> Result<()> {
    panel(31_844_000)
}
