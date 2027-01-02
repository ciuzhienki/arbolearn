//! The real actor collects positions. Reanalyze each position with a frozen snapshot and a copy of the same dynamics.

use super::{Env, Method, Mlp, Ppo, Result, Rng, View};
use arbolearn::rl::{planning::SampledPlanner, reanalyze};
use arbolearn::root::Rule;
use arbolearn::sampled::Widening;
use arbolearn_burn::ppo::{Row, Update};

pub(super) fn teach(
    method: Method,
    agent: &mut Ppo<Mlp, 2>,
    lanes: &[Vec<Row<View, 2>>],
    planning: &mut Rng,
    shuffling: &mut Rng,
) -> Result<(Update, usize)> {
    let mut calls = 0;
    let dynamics = |view: &View, a: &[f32; 2], rng: &mut Rng| {
        calls += 1;
        let mut world = view.state;
        world.step(a, rng)
    };
    let mut teacher = if matches!(method, Method::Sweep) {
        let mut planner = SampledPlanner::sweep(dynamics, agent.policy(), 24);
        planner.target = Rule::Elite(4).into();
        planner
    } else {
        let mut planner = SampledPlanner::new(dynamics, agent.policy(), 24);
        planner.config.outcomes = Widening::ONE;
        planner.config.max_depth = 6;
        planner.config.exploration = 0.5;
        planner
    };
    teacher.gamma = agent.config().gamma;
    let states = || lanes.iter().flatten().map(|row| &row.observation);
    let labels = reanalyze(&mut teacher, states().map(|s| (planning.next_u64(), s)))?;
    let update = agent.distill(states().zip(labels.iter().map(|row| &row.info)), shuffling)?;
    Ok((update, calls))
}

#[test]
fn both_search_teachers_produce_an_actor_that_works_without_the_model() -> Result<()> {
    for method in [Method::Sweep, Method::Tree] {
        let (before, after) = super::experiment(29, method, 10)?;
        assert!(
            after >= 96 && after >= before + 64,
            "{method:?} {before} to {after}"
        );
    }
    Ok(())
}
