//! Retrospective witnesses only. Replay the smallest and largest J128 − J8 in each switch panel. Keep the action identities from both original searches fixed.

use super::super::{Trial, audit::Intervention};
use super::{CAP, GAMMA, Mdp, Policy, READS, Result, STEPS, TASKS, TOL, Task, freeze};
use arbolearn::rl::mdp::PolicyComparison;

const CASES: [(Task, u64, f64); 12] = [
    (Task::Lake, 8_950_039, -0.021831925356852286),
    (Task::Lake, 8_950_068, 0.041141004074352214),
    (Task::Lake, 8_951_058, -0.023026755357449497),
    (Task::Lake, 8_951_196, 0.04355072349519821),
    (Task::Cliff, 8_950_089, -4.562209346129716),
    (Task::Cliff, 8_950_090, 9.552426935779682),
    (Task::Cliff, 8_951_177, -17.54567330561587),
    (Task::Cliff, 8_951_234, 2.9349381145790296),
    (Task::Contracts, 8_950_155, -1.4919557908141794),
    (Task::Contracts, 8_950_101, 2.939115714684887),
    (Task::Contracts, 8_951_082, -2.090522597757153),
    (Task::Contracts, 8_951_133, 2.631015323995025),
];

fn headers() {
    println!("tail_case,task,seed,start,changed,initial_rows,rows8,rows128,j8,j128");
    println!(concat!(
        "tail_edge,task,seed,budget,state,action,source,next,probability,reward,discount,",
        "true_discounted_visits"
    ));
    println!(concat!(
        "tail_read,task,seed,budget,state,contribution128_minus8,played,other,other_gain,",
        "max_q,max_q_gain,true_dynamics,dynamics_gain,true_critic,critic_gain,both,both_gain,",
        "replay_initial_rows,replay_recurrent_rows"
    ));
    println!(concat!(
        "tail_action,task,seed,budget,state,action,visits,prior,q,fitted_optimal_q,true_optimal_q,",
        "predictions,choices,chance,patched_gain"
    ));
}

// Preserve the original law, including repeated outcomes and unreachable states.
// Fitted probabilities describe the search model only. Validate returns with true occupancy.
fn graph(id: &str, trial: &Trial, policy: &Policy, report: &PolicyComparison) -> Result<()> {
    let mut recovered = 0.;
    for (s, (&choice, effect)) in policy.iter().zip(&report.states).enumerate() {
        let Some(a) = choice else { continue };
        for (source, model) in [("real", &trial.task), ("fitted", &trial.fitted)] {
            for edge in model.outcomes(s, a).ok_or("missing selected action")? {
                let visits = effect.discounted_visits;
                if source == "real" {
                    recovered += visits * edge.probability * edge.reward;
                }
                println!(
                    "tail_edge,{id},{s},{a},{source},{},{},{},{},{visits}",
                    edge.next, edge.probability, edge.reward, edge.discount
                );
            }
        }
    }
    assert!((recovered - report.candidate).abs() < TOL);
    Ok(())
}

// Substitute one action on *every* visit to this state. The distribution of future visits may change. Never sum these changes as if they were state contributions.
fn patched(
    model: &Mdp,
    policy: &Policy,
    baseline: f64,
    state: usize,
    action: usize,
) -> Result<f64> {
    if policy.get(state) == Some(&Some(action)) {
        return Ok(0.);
    }
    let mut changed = policy.clone();
    *changed.get_mut(state).ok_or("missing decision")? = Some(action);
    let values = model.evaluate_policy(&changed, GAMMA, STEPS)?;
    Ok(*values.get(model.start()).ok_or("missing start")? - baseline)
}

fn read(
    id: &str,
    trial: &Trial,
    trust: f64,
    budget: u32,
    policy: &Policy,
    other: usize,
    report: &PolicyComparison,
) -> Result<()> {
    let s = trial.root;
    let contribution = report.states.get(s).ok_or("missing state")?.contribution;
    let baseline = if budget == CAP {
        report.candidate
    } else {
        report.baseline
    };
    // The parent freeze routine checks that every slot is legal at each decision.
    // Evaluate each replacement once, even if several interventions choose it.
    let gains = (0..trial.task.actions())
        .map(|a| patched(&trial.task, policy, baseline, s, a))
        .collect::<Result<Vec<_>>>()?;
    let gain = |a: usize| gains.get(a).ok_or("invalid readout");
    let mut run = trial.start(trust, budget, Intervention::default())?;
    run.advance(budget)?;
    let played = run.action()?;
    assert_eq!(policy.get(s), Some(&Some(played)));
    let mut recurrent = run.evaluations();
    let mut rows = run.rows()?;
    rows.sort_unstable_by_key(|row| row.action);
    let priors = trial.priors(trust);
    let mut best = None;
    for row in rows {
        let a = row.action;
        let prior = priors
            .get(s)
            .and_then(|p| p.get(a))
            .ok_or("missing prior")?;
        // Trial's precomputed truth belongs to a sampled root. Recompute here.
        let optimal = trial.task.action_value(s, a, GAMMA, &trial.optimal)?;
        assert!(row.max_residual < TOL);
        assert!((row.q - row.reconstructed()).abs() < TOL);
        if best.is_none_or(|(_, q)| row.q > q) {
            best = Some((a, row.q));
        }
        println!(
            "tail_action,{id},{s},{a},{},{prior},{},{},{optimal},{},{},{},{}",
            row.visits,
            row.q,
            row.reference,
            row.predictions,
            row.choices,
            row.chance,
            gain(a)?
        );
    }
    let (greedy, _) = best.ok_or("empty search")?;
    let mut corrected = String::new();
    for (dynamics, values) in [(true, false), (false, true), (true, true)] {
        // Keep priors fixed, allow the intervention to change the allocation and final readout.
        let mut rerun = trial.start(
            trust,
            budget,
            Intervention {
                dynamics,
                values,
                depth: None,
            },
        )?;
        rerun.advance(budget)?;
        recurrent += rerun.evaluations();
        let action = rerun.action()?;
        corrected.push_str(&format!(",{action},{}", gain(action)?));
    }
    println!(
        "tail_read,{id},{s},{contribution},{played},{other},{},{greedy},{}{corrected},4,{recurrent}",
        gain(other)?,
        gain(greedy)?
    );
    Ok(())
}

fn replay(task: Task, seed: u64, expected: f64, trust: f64) -> Result<()> {
    let mut trial = task.trial(seed)?;
    let [old, new] = freeze(&trial, trust)?;
    let forward = trial
        .task
        .compare_policies(&old.policy, &new.policy, GAMMA, STEPS)?;
    let reverse = trial
        .task
        .compare_policies(&new.policy, &old.policy, GAMMA, STEPS)?;
    assert!((forward.change() - expected).abs() < TOL);
    assert!(forward.residual().abs() < TOL && reverse.residual().abs() < TOL);
    assert_eq!(forward.change(), -reverse.change());
    let changed = old.changes(&new);
    println!(
        "tail_case,{task:?},{seed},{},{changed},{},{},{},{},{}",
        trial.task.start(),
        old.work.initial_rows + new.work.initial_rows,
        old.work.recurrent_rows,
        new.work.recurrent_rows,
        forward.baseline,
        forward.candidate
    );
    for (budget, current, other, occupancy) in [
        (READS[0], &old.policy, &new.policy, &reverse),
        (CAP, &new.policy, &old.policy, &forward),
    ] {
        let id = format!("{task:?},{seed},{budget}");
        graph(&id, &trial, current, occupancy)?;
        for (s, (&a, &b)) in current.iter().zip(other).enumerate() {
            if a != b {
                trial.root = s;
                read(
                    &id,
                    &trial,
                    trust,
                    budget,
                    current,
                    b.ok_or("missing alternative")?,
                    &forward,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "two extreme changes per task and panel, diagnostic only"]
fn inspect_budget_tails() -> Result<()> {
    headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for &(which, seed, delta) in &CASES {
            if task == which {
                replay(task, seed, delta, trust)?;
            }
        }
    }
    Ok(())
}
