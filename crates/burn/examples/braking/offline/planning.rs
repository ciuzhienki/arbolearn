//! Keep the fitted network, evaluation starts, and simulator fixed. Change only how far to look ahead and which value to use at the leaves.

use super::*;
use arbolearn::rl::planning::Target;

pub(super) fn compare(agent: &Dqn<Mlp>, seed: u64, evaluation: u64) -> Result<()> {
    let source = agent.policy(Rule::GREEDY);
    let value = ValuePolicy::new(source, Rule::GREEDY);
    let mut scored = Scored::new(simulator()?, value, ScoreUse::Value);
    print!("Step {seed}, fitted, ");
    super::super::evaluate(&mut OneStep::new(&mut scored), evaluation)?;
    let scored = sweep(scored, "fitted", seed, evaluation)?;
    budget::audit(scored, &format!("fit-{seed}"), evaluation, [24, 48])
}

pub(super) fn baseline(evaluation: u64) -> Result<()> {
    print!("Step {evaluation}, zero, ");
    super::super::evaluate(&mut OneStep::new(&mut simulator()?), evaluation)?;
    let model = sweep(simulator()?, "zero", evaluation, evaluation)?;
    budget::audit(model, "zero", evaluation, [12, 24])
}

fn sweep<M: Model<[f32; 2], usize, Utility = f64>>(
    model: M,
    critic: &str,
    seed: u64,
    evaluation: u64,
) -> Result<M> {
    let mut planner = Planner::new(model, 3);
    planner.spec.noise = Noise::Zero;
    for budget in [3, 6, 12, 24, 48, 96] {
        planner.spec.budget = Some(budget);
        print!("Search {seed}, {critic}, {budget}, ");
        let path = budget::evaluate(&mut planner.recurrent(), evaluation)?;
        budget::inspect(&mut planner, path, budget)?;
        if matches!(budget, 6 | 12 | 24 | 48) {
            planner.play = Play::Improved;
            planner.target = Target::Weighted(Rule::GREEDY);
            print!("Root {seed}, {critic}, {budget}, ");
            let path = budget::evaluate(&mut planner.recurrent(), evaluation)?;
            planner.play = Play::Recommended;
            planner.target = Target::Improved;
            budget::inspect(&mut planner, path, budget)?;
            for (rule, name) in [(Rule::Visits, "Visits"), (Rule::GREEDY, "Greedy")] {
                print!("{name} {seed}, {critic}, {budget}, ");
                let scores = planner.recurrent().revalued(rule, 0);
                let path =
                    budget::evaluate(&mut ValuePolicy::new(scores, Rule::GREEDY), evaluation)?;
                budget::inspect(&mut planner, path, budget)?;
            }
        }
    }
    Ok(planner.evaluator)
}

#[test]
fn composed_models_preserve_the_old_flat_bootstrap_labels() -> Result<()> {
    use arbolearn::rl::returns::bootstrap_returns;
    let obs = [
        View::new([0.18, -0.2], [2, 0, 1]),
        View::new([-1.55, -0.6], [0, 1, 2]),
        View::new([0.05, 0.], [1, 0, 2]),
    ];
    let steps = obs
        .iter()
        .flat_map(|o| o.actions.iter().map(|&a| motion(&o.state, a)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert!(steps.iter().any(|s| s.end.done()) && steps.iter().any(|s| !s.end.done()));
    for horizon in [None, Some(NonZeroU32::MIN)] {
        let mut planner = Planner::new(simulator()?, 32);
        planner.spec.noise = Noise::Zero;
        let mut teacher = planner.recurrent();
        if let Some(horizon) = horizon {
            teacher = teacher.with_horizon(horizon);
        }
        let labels = bootstrap_returns(&steps, &mut teacher, GAMMA, 0, None)?;
        let mut model = Scored::new(simulator()?, Nested::new(teacher, 0), ScoreUse::Value);
        model.scope = PriorScope::Interior;
        let scores = OneStep::new(&mut model).values(&obs.each_ref())?;
        let obtained = scores
            .into_iter()
            .flat_map(|s| s.values.into_iter().map(|(_, v)| v))
            .collect::<Vec<_>>();
        assert_eq!(obtained, labels);
    }
    Ok(())
}
