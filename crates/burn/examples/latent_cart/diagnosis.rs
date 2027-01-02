//! Measure errors on fixed recorded actions and intervene on the reward alone.

use super::*;
use arbolearn::rl::latent::State;

#[derive(Default, Clone, Copy)]
struct Errors {
    count: usize,
    policy: f64,
    value: f64,
    reward: f64,
    continuation: f64,
}

impl Errors {
    // For two actions the discrepancy on action zero is total variation.
    fn add(&mut self, actual: &State, simulated: &State, row: &cart_model::Sample) -> Result<()> {
        let p = |s: &State| -> Result<f64> {
            Ok(f64::from(
                *s.policy(&[0, 1])?.first().ok_or("empty policy")?,
            ))
        };
        let (reward, continuation) = simulated.outcome(row.action)?;
        self.count += 1;
        self.policy += (p(actual)? - p(simulated)?).abs();
        self.value += (actual.value() - simulated.value()).abs() / SCALE;
        self.reward += (row.next.reward - reward / SCALE).abs();
        self.continuation += (row.next.continuation() - continuation).abs();
        Ok(())
    }
}

// Start from the real encoded state at each step in fresh random episodes.
// Follow only the logged actions. Compare to independently encoding the observations.
pub(super) fn drift(model: &Weights, features: Features, seed: u64) -> Result<()> {
    let rows = record(81247, 2048)?;
    let mut errors = [Errors::default(); 17];
    let mut estimates: Vec<State> = Vec::new();
    let mut carry = None;
    for (last, row) in stream(&rows) {
        let input = features.input(last.map(|(s, _)| s), &row.observation);
        let previous = carry.as_ref().map(|(h, a, r)| (h, *a, *r));
        let actual = model.encode(&input.state, previous)?;
        estimates.insert(0, actual.clone());
        estimates.truncate(errors.len());
        for (state, e) in estimates.iter_mut().zip(&mut errors) {
            e.add(&actual, state, row)?;
            *state = model.imagine(state, row.action)?;
        }
        carry = Some((actual, row.action, row.next.reward * SCALE));
        if row.next.end.done() {
            carry = None;
            estimates.clear();
        }
    }
    for (depth, e) in errors.into_iter().enumerate() {
        if matches!(depth, 0 | 1 | 2 | 3 | 4 | 8 | 16) {
            let n = e.count as f64;
            println!(
                "Drift, {seed}, {features:?}, {depth}, {}, {:.5}, {:.5}, {:.5}, {:.5}",
                e.count,
                e.policy / n,
                e.value / n,
                e.reward / n,
                e.continuation / n
            );
        }
    }
    Ok(())
}

// Every push pays one, including at failure. Replace just the reward columns.
// Real encodings, predicted continuation, dynamics, values and logits are unchanged.
fn known_reward(model: &Weights) -> Result<Weights> {
    let shape = model.shape();
    let [_, _, (inputs, width)] = shape.layers();
    let a = shape.actions();
    let mut data = model.parameters().to_vec();
    let start = data.len() - (inputs + 1) * width;
    for (i, row) in data
        .get_mut(start..)
        .ok_or("no head")?
        .chunks_exact_mut(width)
        .enumerate()
    {
        row.get_mut(a + 1..2 * a + 1)
            .ok_or("no rewards")?
            .fill(if i == inputs { SCALE as f32 } else { 0. });
    }
    Ok(Weights::new(shape, data)?)
}

pub(super) fn reward(
    model: &Weights,
    features: Features,
    seed: u64,
    test: u64,
    trials: usize,
) -> Result<()> {
    let fixed = known_reward(model)?;
    for (visits, depth) in [(8, 1), (8, 3), (32, 3), (8, 0), (32, 0)] {
        let (report, calls) = score(
            &fixed,
            features,
            Method::Search(visits, depth),
            test,
            trials,
        )?;
        println!(
            "Known, {seed}, {features:?}, {visits}, {depth}, {:.3}, {calls}",
            report.mean_length()
        );
    }
    Ok(())
}

// With two moves and even budgets, both moves get exactly half the visits.
// Quadrupling the budget doubles the standardized value score at fixed Q and fixed residuals. Doubling the root logits compensates for that change.
pub(super) fn calibrate(
    model: &Weights,
    features: Features,
    seed: u64,
    test: u64,
    trials: usize,
) -> Result<()> {
    use arbolearn::rl::{
        control::Boltzmann,
        planning::{Guided, PriorScope},
    };
    let mut short = Planner::new(model.model(GAMMA)?, 8);
    let mut long = Planner::new(model.model(GAMMA)?, 32);
    let mut guide = Guided::new(model.model(GAMMA)?, Boltzmann::new(0.5)?, |s, _, a| {
        s.outputs().get(a).copied().map_or(f64::NAN, f64::from)
    });
    guide.scope = PriorScope::Root;
    let mut adjusted = Planner::new(guide, 32);
    // Match the visit factor used with eight visits split between two actions.
    let mut capped = Planner::new(model.model(GAMMA)?, 32);
    capped.config.root_scale_limit = NonZeroU32::new(4);
    capped.spec.noise = Noise::Zero;
    short.spec.noise = Noise::Zero;
    long.spec.noise = Noise::Zero;
    adjusted.spec.noise = Noise::Zero;
    let mut rng = Rng::new(0);
    let mut env = model.environment(features.live());
    let mut obs = env.reset(&mut rng)?;
    let mut draws = Rng::new(71);
    let mut one = model.model(GAMMA)?;
    let mut backup = OneStep::new(&mut one);
    let mut flips = 0;
    let mut toward_q = 0;
    let mut capped_flips = 0;
    let mut residual = 0;
    let mut step_rng = Rng::new(811);
    for _ in 0..2048 {
        let q = backup.act(&obs, &mut draws)?.action;
        let h = NonZeroU32::MIN;
        let a = short
            .recurrent()
            .with_horizon(h)
            .act(&obs, &mut draws)?
            .action;
        let b = long
            .recurrent()
            .with_horizon(h)
            .act(&obs, &mut draws)?
            .action;
        let c = adjusted
            .recurrent()
            .with_horizon(h)
            .act(&obs, &mut draws)?
            .action;
        let d = capped
            .recurrent()
            .with_horizon(h)
            .act(&obs, &mut draws)?
            .action;
        flips += usize::from(a != b);
        capped_flips += usize::from(a != d);
        toward_q += usize::from(a != b && b == q);
        residual += usize::from(a != c);
        let step = env.step(&usize::from(step_rng.open01() > 0.5), &mut rng)?;
        obs = if step.end.done() {
            env.reset(&mut rng)?
        } else {
            step.observation
        };
    }
    println!("Calibration, {seed}, {features:?}, {flips}, {toward_q}, {residual}, {capped_flips}");
    for depth in [1, 3, 0] {
        let mut policy = adjusted.recurrent();
        if let Some(limit) = NonZeroU32::new(depth) {
            policy = policy.with_horizon(limit);
        }
        let report = evaluate(
            model.environment(features.live()),
            &mut policy,
            test,
            trials,
            CartPole::LIMIT,
        )?;
        let mut policy = capped.recurrent();
        if let Some(limit) = NonZeroU32::new(depth) {
            policy = policy.with_horizon(limit);
        }
        let limited = evaluate(
            model.environment(features.live()),
            &mut policy,
            test,
            trials,
            CartPole::LIMIT,
        )?;
        let short = score(model, features, Method::Search(8, depth), test, trials)?.0;
        let long = score(model, features, Method::Search(32, depth), test, trials)?.0;
        println!(
            "Calibrated, {seed}, {features:?}, {depth}, {:.3}, {:.3}, {:.3}, {:.3}",
            short.mean_length(),
            long.mean_length(),
            report.mean_length(),
            limited.mean_length()
        );
    }
    Ok(())
}

// Keep the model and visit budget fixed while changing the weight on rewards and evaluations farther down each simulated path.
pub(super) fn traces(
    model: &Weights,
    features: Features,
    seed: u64,
    test: u64,
    trials: usize,
) -> Result<()> {
    use arbolearn::rl::planning::LambdaModel;
    for lambda in [0., 0.25, 0.5, 0.75, 1.] {
        for visits in [8, 32] {
            let traced = LambdaModel::new(model.model(GAMMA)?, lambda)?;
            let mut planner = Planner::new(Measured::new(traced), visits);
            planner.spec.noise = Noise::Zero;
            let report = evaluate(
                model.environment(features.live()),
                &mut planner.recurrent(),
                test,
                trials,
                CartPole::LIMIT,
            )?;
            let work = planner.evaluator.counts().recurrent_rows;
            println!(
                "Trace, {seed}, {features:?}, {lambda}, {visits}, {:.6}, {work}",
                report.mean_length()
            );
        }
    }
    Ok(())
}

// Test a fixed trace weight and a fixed calibration on fresh fits and initial states. No per-fit or test-set selection.
pub(super) fn confirm(
    model: &Weights,
    features: Features,
    seed: u64,
    test: u64,
    trials: usize,
) -> Result<()> {
    use arbolearn::rl::{
        control::Boltzmann,
        planning::{Guided, LambdaModel, PriorScope},
    };
    let direct = score(model, features, Method::Policy, test, trials)?
        .0
        .mean_length();
    let backup = score(model, features, Method::Backup, test, trials)?
        .0
        .mean_length();
    println!("Control, {seed}, {direct:.6}, {backup:.6}");
    for lambda in [1., 0.75] {
        for visits in [8, 32] {
            let traced = LambdaModel::new(model.model(GAMMA)?, lambda)?;
            let mut planner = Planner::new(traced, visits);
            planner.spec.noise = Noise::Zero;
            let report = evaluate(
                model.environment(features.live()),
                &mut planner.recurrent(),
                test,
                trials,
                CartPole::LIMIT,
            )?;
            println!(
                "Test, {seed}, {lambda}, {visits}, 1, {:.6}",
                report.mean_length()
            );
        }
        let traced = LambdaModel::new(model.model(GAMMA)?, lambda)?;
        let mut guide = Guided::new(traced, Boltzmann::new(0.5)?, |s, _, a| {
            s.outputs().get(a).copied().map_or(f64::NAN, f64::from)
        });
        guide.scope = PriorScope::Root;
        let mut calibrated = Planner::new(guide, 32);
        calibrated.spec.noise = Noise::Zero;
        let report = evaluate(
            model.environment(features.live()),
            &mut calibrated.recurrent(),
            test,
            trials,
            CartPole::LIMIT,
        )?;
        println!("Test, {seed}, {lambda}, 32, 2, {:.6}", report.mean_length());
    }
    Ok(())
}
