//! Plan from a partial value function, then run the policy in the native task.
use arbolearn::rl::{evaluate_batch, planning::FiniteModel};
use arbolearn_device::{Config, RootPolicy, Rule, Table};
use arbolearn_envs::FrozenLake;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lake = FrozenLake::dry();
    let model = lake.model()?;
    let gamma = 0.97;
    // Only propagate the reward three steps. The start is six moves from the goal.
    let short = model.value_iteration(gamma, 0.0, 3)?;
    let exact = model.value_iteration(gamma, 1.0e-10, 100)?;
    let mut finite = FiniteModel::new(&model, gamma, None)?;
    let table = Table::from_finite(&finite)?;
    #[cfg(feature = "cuda")]
    let table = table.cuda(0);
    // Only upload the new critic on CUDA. The CPU and GPU tables use the same state order.
    let updated = table.with_values(&finite.update_values(&short.values)?)?;
    let mut actor = updated.planner(Config {
        budget: 256,
        max_depth: Some(4),
        root: Some(RootPolicy::Interior),
        rule: Rule::Uct { c: 0.5 },
        ..Default::default()
    });
    let report = evaluate_batch(FrozenLake::dry, &mut actor, 17, 32, 100, 32)?;
    let initial = short.values.get(model.start()).ok_or("missing state")?;
    let optimal = exact.values.get(model.start()).ok_or("missing solution")?;
    println!(
        "Three-sweep start estimate {initial:.4}, optimal discounted value {optimal:.4}, mean episode reward {:.2}, timeouts {}/32",
        report.mean_reward(),
        report.truncated()
    );
    if report.mean_reward() != 1.0 {
        return Err("planner missed the goal".into());
    }
    Ok(())
}
