//! Change which legal actions the frozen actor proposes. Use the same teacher format, real budget, and optimizer.

use super::{CategoricalPpo, JOBS, Method, Mlp, Queue, Result, Rng, View};
use arbolearn::rl::{
    Decision,
    control::ValuePolicy,
    planning::{Candidates, Enumerated, OneStep, Planner, Target},
    reanalyze,
};
use arbolearn::root::{Rule, TrainingTargets};
use arbolearn::search::Noise;
use arbolearn_burn::ppo::{CategoricalRow, Update};
use std::num::NonZeroU16;

#[path = "budget.rs"]
mod budget;
pub(super) use budget::budget;

pub(super) fn teach(
    method: Method,
    agent: &mut CategoricalPpo<Mlp>,
    lanes: &[Vec<CategoricalRow<[f32; JOBS]>>],
    planning: &mut Rng,
    shuffle: &mut Rng,
) -> Result<(Update, usize)> {
    let states = || lanes.iter().flatten().map(|row| &row.observation);
    let (labels, calls) = analyze(method, agent, states(), planning)?;
    let report = agent.distill(states().zip(labels.iter().map(|row| &row.info)), shuffle)?;
    Ok((report, calls))
}

type Label = Decision<usize, TrainingTargets<usize>>;

fn analyze<'a>(
    method: Method,
    agent: &CategoricalPpo<Mlp>,
    states: impl IntoIterator<Item = &'a View>,
    planning: &mut Rng,
) -> Result<(Vec<Label>, usize)> {
    let mut calls = 0;
    let mut step = |state: &[f32; JOBS], action: usize| {
        calls += 1;
        Queue {
            durations: *state,
            ..Default::default()
        }
        .serve(action)
    };
    let inputs = states.into_iter().map(|obs| (planning.next_u64(), obs));
    let labels = match method {
        Method::Ppo => return Err("PPO learns directly from the collected rows".into()),
        Method::OneStep => {
            let mut model = Enumerated::new(step, agent.policy());
            let mut teacher = ValuePolicy::new(OneStep::new(&mut model), Rule::GREEDY);
            reanalyze(&mut teacher, inputs)?
        }
        Method::Sampled => {
            let model = Candidates::new(
                NonZeroU16::new(4).ok_or("empty menu")?,
                |obs: &View, a: &usize| step(&obs.state, *a),
                agent.policy(),
            );
            let mut planner = Planner::new(model, 16).with_rule(Rule::GREEDY);
            planner.spec.noise = Noise::Zero;
            reanalyze(&mut planner.proposed(), inputs)?
        }
        Method::Tree | Method::Recommended => {
            let model = Enumerated::new(step, agent.policy());
            let labels = if matches!(method, Method::Recommended) {
                Target::Recommended
            } else {
                Target::Weighted(Rule::GREEDY)
            };
            let mut planner = Planner::new(model, 16).with_target(labels);
            planner.spec.noise = Noise::Zero;
            planner.config.search_single_action = true;
            reanalyze(&mut planner.recurrent(), inputs)?
        }
    };
    Ok((labels, calls))
}

// Compare the actual greedy actor and all four teachers on the same states, independent of the training policy's visitation frequencies.
fn held_out() -> Result<Vec<View>> {
    use super::Env;
    let mut rng = Rng::new(872119);
    let mut states = Vec::new();
    for _ in 0..128 {
        let mut queue = Queue::default();
        queue.reset(&mut rng)?;
        for mask in 1usize..1 << JOBS {
            if mask.count_ones() < 2 {
                continue;
            }
            queue.durations = std::array::from_fn(|i| {
                if mask & (1 << i) == 0 {
                    0.
                } else {
                    queue.original.get(i).copied().unwrap_or_default()
                }
            });
            states.push(queue.view());
        }
    }
    Ok(states)
}

pub(super) fn audit(agent: &CategoricalPpo<Mlp>) -> Result<()> {
    let states = held_out()?;
    let n = states.len() as f64;
    let actor = reanalyze(&mut agent.greedy(), states.iter().map(|s| (0, s)))?;
    let mut policy = 0.;
    for (obs, decision) in states.iter().zip(actor) {
        policy += regret(obs, decision.action)?;
    }
    println!("audit roots={} actor={:.7}", states.len(), policy / n);
    for method in [
        Method::OneStep,
        Method::Sampled,
        Method::Tree,
        Method::Recommended,
    ] {
        let (labels, calls) = analyze(method, agent, &states, &mut Rng::new(98131))?;
        let (mut missing, mut ranking) = (0., 0.);
        for (obs, decision) in states.iter().zip(labels) {
            let mut expected = 0.;
            let mut best = f64::INFINITY;
            // The rule retains evaluated slots of zero probability and also repeated slots.
            for (action, probability) in decision.info.policy {
                let loss = regret(obs, action)?;
                best = best.min(loss);
                expected += loss * probability;
            }
            if !best.is_finite() || !expected.is_finite() || expected + 1e-12 < best {
                return Err("invalid teacher estimate".into());
            }
            missing += best;
            ranking += expected - best;
        }
        println!(
            "teacher={method:?} missing={:.7} ranking={:.7} total={:.7} model_steps={calls}",
            missing / n,
            ranking / n,
            (missing + ranking) / n
        );
    }
    Ok(())
}

// Move a job from its sorted position to the front. Every adjacent exchange with a shorter job adds their difference to total completion time.
fn regret(view: &View, action: usize) -> Result<f64> {
    let &duration = view
        .state
        .get(action)
        .filter(|&&x| x > 0.)
        .ok_or("illegal job")?;
    Ok(view
        .state
        .iter()
        .filter(|&&t| 0. < t && t < duration)
        .map(|&t| f64::from(duration) - f64::from(t))
        .sum())
}

#[test]
fn regret_counts_each_delayed_shorter_job_once() -> Result<()> {
    let obs = View::new([3., 0., 1., 3.], [0, 2, 3]);
    assert_eq!(regret(&obs, 0)?, 2.);
    assert_eq!(regret(&obs, 3)?, 2.);
    assert_eq!(regret(&obs, 2)?, 0.);
    assert!(regret(&obs, 1).is_err());
    Ok(())
}

#[test]
fn the_trained_actor_can_schedule_jobs_after_discarding_the_search() -> Result<()> {
    let (before, after, _) = super::experiment(47, Method::Tree, 10)?;
    assert!(
        (0.0..0.04).contains(&after) && after < before / 3.,
        "{before} to {after}"
    );
    Ok(())
}
