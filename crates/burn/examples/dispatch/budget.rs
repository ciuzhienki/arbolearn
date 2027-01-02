//! Attribute a change in the highest-Q action to critic errors and suboptimal choices below it.
//! The exact completion cost is used only after search. The actor, simulator, and allocation see no reference scores.

use super::{
    CategoricalPpo, Enumerated, JOBS, Mlp, Noise, Planner, Queue, Result, Rng, View, held_out,
    regret,
};
use arbolearn::model::ModelOutcome;
use arbolearn::rl::{planning::RolloutPlan, reanalyze};
use arbolearn::root::{Branch, Rule};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
struct Score {
    action: usize,
    visits: u64,
    regret: f64,
    q: f64,
    critic: f64,
    exploration: f64,
    greedy: f64,
}

fn optimum(obs: &View) -> f64 {
    -Queue {
        original: obs.state,
        ..Default::default()
    }
    .optimum()
}

fn check(a: f64, b: f64) -> Result<()> {
    if (a - b).abs() > 1e-9 || !a.is_finite() || !b.is_finite() {
        return Err(format!("failed to reconstruct {a} from {b}").into());
    }
    Ok(())
}

struct Row {
    scores: Vec<Score>,
    lines: Vec<Vec<usize>>,
    actual: f64,
    recommended: f64,
    leaders: f64,
    eliminated: f64,
    exact_leaves: f64,
    optimal_moves: f64,
    greedy: f64,
}

fn row(obs: &View, outcome: ModelOutcome<'_, usize, f64>) -> Result<Row> {
    let mut scores = Vec::new();
    for result in outcome.explain(obs, |before, edge| -> Result<_> {
        let next = Queue {
            durations: before.state,
            ..Default::default()
        }
        .serve(edge.action)?;
        let backup = edge.backup().ok_or("missing edge")?;
        check(next.reward, backup.reward)?;
        check(next.discount, backup.discount)?;
        let reference = optimum(&next.observation);
        Ok((next.observation, reference))
    })? {
        let action = result.action;
        let regret = regret(obs, action)?;
        check(result.reference, optimum(obs) - regret)?;
        check(result.max_residual, 0.)?;
        check(result.chance, 0.)?;
        scores.push(Score {
            action,
            visits: result.visits,
            regret,
            q: result.q,
            critic: result.predictions,
            exploration: -result.choices,
            greedy: result.greedy,
        });
    }
    if scores.len() != obs.actions.len() {
        return Err("budget failed to cover the root".into());
    }
    let loss = |score: fn(&Score) -> f64| -> Result<f64> {
        let targets =
            Rule::GREEDY.targets(0, scores.iter().map(|s| Branch::new(s.regret, score(s))))?;
        Ok(targets.policy.iter().map(|(gap, p)| gap * p).sum())
    };
    let actual = loss(|s| s.q)?;
    // Read the policy's real labels independently, including tied scores.
    let mut target = 0.;
    let mut eliminated = 0.;
    let shortlist = outcome.halving().ok_or("missing halving schedule")?;
    for (a, p) in outcome.targets_with(Rule::GREEDY)?.policy {
        let cost = p * regret(obs, a)?;
        target += cost;
        if !shortlist.survivors().any(|s| s == a) {
            eliminated += cost;
        }
    }
    check(target, actual)?;
    let recommended = regret(
        obs,
        outcome.played_action().ok_or("missing recommendation")?,
    )?;
    let max_visits = scores.iter().map(|s| s.visits).max().ok_or("empty root")?;
    let leaders = Rule::GREEDY.targets(
        0,
        scores
            .iter()
            .filter(|s| s.visits == max_visits)
            .map(|s| Branch::new(s.regret, s.q)),
    )?;
    Ok(Row {
        actual,
        recommended,
        leaders: leaders.policy.iter().map(|(gap, p)| gap * p).sum(),
        eliminated,
        exact_leaves: loss(|s| s.q - s.critic)?,
        optimal_moves: loss(|s| s.q + s.exploration)?,
        greedy: loss(|s| s.greedy)?,
        scores,
        lines: outcome
            .variations(JOBS)
            .map(|(_, actions)| actions)
            .collect(),
    })
}

pub(in super::super) fn budget(agent: &CategoricalPpo<Mlp>) -> Result<()> {
    let states = held_out()?;
    let actor = reanalyze(&mut agent.greedy(), states.iter().map(|s| (0, s)))?;
    let base = states
        .iter()
        .zip(&actor)
        .map(|(obs, a)| regret(obs, a.action))
        .collect::<Result<Vec<_>>>()?;
    // All nontrivial subsets are already in the evaluation batch. Cache the frozen actor's decisions to finish partial lines without another network call.
    let actions = states
        .iter()
        .zip(&actor)
        .map(|(s, a)| (s.state.map(f32::to_bits), a.action))
        .collect::<HashMap<_, _>>();
    let tail = |_: usize, s: &View| match s.actions.as_slice() {
        [forced] => Ok(*forced),
        _ => actions
            .get(&s.state.map(f32::to_bits))
            .copied()
            .ok_or("missing actor choice"),
    };
    let replay = |s: &View, a: &usize| {
        Queue {
            durations: s.state,
            ..Default::default()
        }
        .serve(*a)
    };
    let mut plans = Vec::new();
    let mut replayed = 0;
    let mut baseline = 0.;
    let mut sweep = 0.;
    for obs in &states {
        let mut plan = RolloutPlan::new(obs.clone(), replay, obs.actions.len(), 1.)?;
        let trial = plan.try_rollout(tail)?;
        baseline += optimum(obs) - trial.value;
        replayed += trial.steps;
        for &a in &obs.actions {
            replayed += plan.try_prefix([a], tail)?.steps;
        }
        sweep += optimum(obs) - plan.value().ok_or("missing plan")?;
        plans.push(plan);
    }
    let n = states.len() as f64;
    println!(
        "episode_actor={:.8} first_move_sweep={:.8} checked_steps={replayed}",
        baseline / n,
        sweep / n
    );
    let mut previous: Vec<Row> = Vec::new();
    println!(
        "roots={} actor={:.8}",
        states.len(),
        base.iter().sum::<f64>() / n
    );
    for visits in [4, 8, 16, 32, 64, 128] {
        let step = |state: &[f32; JOBS], a| {
            Queue {
                durations: *state,
                ..Default::default()
            }
            .serve(a)
        };
        let mut planner = Planner::new(Enumerated::new(step, agent.policy()), visits);
        planner.spec.noise = Noise::Zero;
        planner.config.search_single_action = true;
        let mut rng = Rng::new(98131);
        let rows = planner
            .recurrent()
            .inspect(states.iter().map(|obs| (rng.next_u64(), obs)), row)?
            .into_iter()
            .collect::<Result<Vec<Row>>>()?;
        let mut guarded = 0.;
        let mut first = 0.;
        let mut improved = 0;
        for ((record, obs), plan) in rows.iter().zip(&states).zip(&mut plans) {
            let before = plan.value().ok_or("missing plan")?;
            for path in &record.lines {
                replayed += plan.try_prefix(path.iter().copied(), tail)?.steps;
            }
            let after = plan.value().ok_or("missing path")?;
            let remaining = optimum(obs) - after;
            if after < before || remaining < -1e-9 {
                return Err("invalid retained return".into());
            }
            improved += usize::from(after > before);
            guarded += remaining;
            first += regret(obs, *plan.actions().next().ok_or("empty plan")?)?;
        }
        println!(
            "retained_first={:.8} retained_episode={:.8} improved={improved} checked_steps={replayed}",
            first / n,
            guarded / n
        );
        let avg = |field: fn(&Row) -> f64| rows.iter().map(field).sum::<f64>() / n;
        println!(
            "recommended={:.8} leaders={:.8} eliminated={:.8}",
            avg(|s| s.recommended),
            avg(|s| s.leaders),
            avg(|s| s.eliminated)
        );
        let worse = rows
            .iter()
            .zip(&base)
            .filter(|(s, b)| s.actual > **b)
            .count();
        println!(
            "visits={visits} actual={:.8} exact_leaves={:.8} optimal_moves={:.8} greedy={:.8} worse_than_actor={worse}",
            avg(|s| s.actual),
            avg(|s| s.exact_leaves),
            avg(|s| s.optimal_moves),
            avg(|s| s.greedy)
        );
        let losses = rows
            .iter()
            .zip(&previous)
            .enumerate()
            .filter(|(_, (s, b))| s.actual > b.actual);
        if let Some((index, (new, old))) = losses.clone().max_by(|(_, (a, b)), (_, (c, d))| {
            (a.actual - b.actual).total_cmp(&(c.actual - d.actual))
        }) {
            println!(
                "worse_than_half={} worst={index} delta={:.8}",
                losses.count(),
                new.actual - old.actual
            );
            for (name, r) in [("before", old), ("after", new)] {
                for s in &r.scores {
                    println!(
                        "{name} job={} count={} regret={:.8} q={:.8} critic={:.8} exploration={:.8}",
                        s.action, s.visits, s.regret, s.q, s.critic, s.exploration
                    );
                }
            }
        }
        previous = rows;
    }
    Ok(())
}
