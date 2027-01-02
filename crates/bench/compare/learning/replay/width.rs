//! Replay identical frozen validation policies at every permitted batch width.
use super::super::{Dqn, Mlp, default_device, policy};
use super::{
    Actor, Env, Measured, Meter, N, Report, Result, Task, Trace, Trial, View, evaluate_batch, trial,
};
use arbolearn::rng::Rng;
use serde_json::{Value, json};
use std::time::Instant;

fn profile(trace: Trace, report: Report, ns: u128, leaf: bool) -> Result<Value> {
    if trace.started != N || report.episodes().len() != N {
        return Err("expected a full panel".into());
    }
    let mut paths = Vec::new();
    for (ep, actions) in report.episodes().iter().zip(trace.actions) {
        if ep.steps != actions.len() {
            return Err("wrong episode order".into());
        }
        let path = actions.iter().map(usize::to_string).collect::<String>();
        paths.push(json!([path, ep.reward, format!("{:?}", ep.end)]));
    }
    let mut previous = 0;
    let mut calls = 0;
    let mut edges = 0;
    let mut active = 0;
    for &(width, count, scores) in &trace.turns {
        active += width;
        if !leaf || scores != previous {
            calls += 1
        }
        edges = count;
        previous = scores;
    }
    let rows = if leaf { previous } else { active };
    Ok(
        json!({"elapsed":ns,"episodes":paths,"calls":calls,"rows":rows,"model":edges,"steps":active,"batches":trace.turns.len(),"reward":report.mean_reward()}),
    )
}

fn measure<E, const I: usize>(
    spec: &Task<E, I>,
    actor: &Actor,
    seed: u64,
    width: usize,
) -> Result<(Value, Value)>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let mut roots = Trace::default();
    let mut leaves = Trace::default();
    let mut direct = Measured {
        meter: &Meter::default(),
        trace: &mut roots,
        inner: actor.clone(),
    };
    let follow = actor.clone();
    let start = Instant::now();
    let a = evaluate_batch(E::default, &mut direct, seed, N, spec.limit, width)?;
    let da = start.elapsed().as_nanos();
    let start = Instant::now();
    let Trial::Full(b) = trial(spec, follow, &mut leaves, seed, None, width)? else {
        return Err("missing full Search".into());
    };
    let db = start.elapsed().as_nanos();
    Ok((profile(roots, a, da, false)?, profile(leaves, b, db, true)?))
}

pub(in super::super) fn run<E, const I: usize>(
    spec: &Task<E, I>,
    agent: &Dqn<Mlp>,
    panel: &str,
    i: u64,
    seed: u64,
    test: u64,
) -> Result<()>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let model = Dqn::new(
        agent.model().clone().with_reductions(),
        &default_device(),
        agent.config(),
    )?;
    if agent.model().export()? != model.model().export()? {
        return Err("weights changed".into());
    }
    let mut policies = [(false, policy(agent)), (true, policy(&model))];
    let mut widths = (1..=N).collect::<Vec<_>>();
    Rng::new(seed).shuffle(&mut widths);
    let validation = test + 1009;
    for width in widths {
        let reductions_first = !(i + width as u64).is_multiple_of(2);
        if policies.first().is_some_and(|x| x.0 != reductions_first) {
            policies.reverse();
        }
        for (reduced, actor) in &policies {
            let (direct, search) = measure(spec, actor, validation, width)?;
            let record = json!({"panel":panel,"task":spec.name,"i":i,"seed":seed,"test":test,"validation":validation,"width":width,"reduced":reduced,"direct":direct,"search":search});
            println!("\nWIDTH_COST {record}");
        }
    }
    Ok(())
}
