//! Reuse one behavior data set with a table, a greedy lookahead, and the improved MCTS policy.
//! The tiny environment lets us enumerate every behavior trajectory and check the exact average.

use arbolearn::rl::{
    ActionEvaluator, ActionQuery, Discrete, Step, Transition,
    control::{Behavior, EpsilonGreedy, FrozenActions, FrozenPolicy, QTable, ValuePolicy},
    mdp::{Branch, Mdp},
    planning::{FiniteModel, OneStep, Planner},
    returns::{TraceConfig, reanalyze_returns, reanalyze_vtrace},
};
use arbolearn::{
    root::{Rule, TrainingTargets},
    search::Noise,
};
use std::num::{NonZeroU32, NonZeroUsize};

type View = Discrete<usize, usize>;
type Row = Transition<View, usize, f64, Behavior>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const GAMMA: f64 = 0.5;

fn environment() -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 1.)], vec![]],
            vec![
                vec![Branch::new(0.5, 2, 1.), Branch::new(0.5, 2, 7.)],
                vec![Branch::new(1., 2, 2.)],
            ],
            vec![vec![], vec![]],
        ],
    )?)
}

// The behavior policy always advances, then flips an independent fair coin.
fn replay(mdp: &Mdp) -> Result<(Vec<Row>, Vec<f64>)> {
    let mut rows = Vec::new();
    let mut weights = Vec::new();
    for action in [0, 1] {
        for branch in mdp.outcomes(1, action).ok_or("missing outcome")? {
            weights.push(0.5 * branch.probability);
            let choice = Discrete::new(1, [0, 1]);
            rows.push(Row {
                observation: Discrete::new(0, [0]),
                action: 0,
                info: Behavior { probability: 1. },
                next: Step::new(choice.clone(), 1.),
            });
            rows.push(Row {
                observation: choice,
                action,
                info: Behavior { probability: 0.5 },
                next: Step::terminal(Discrete::new(2, []), branch.reward),
            });
        }
    }
    Ok((rows, weights))
}

// Revalue the actual search tree. The example has a single root move and at most three outcomes after it.
fn tree_value(model: &Mdp, state: usize, discount: f64) -> Result<f64> {
    let mut planner = Planner::new(FiniteModel::new(model, discount, None)?, 128);
    planner.spec.noise = Noise::Zero;
    planner.config.search_single_action = true;
    let obs = View::new(state, [0]);
    let roots = planner
        .recurrent()
        .inspect([(5, &obs)], |_, tree| tree.revalue(Rule::GREEDY))?;
    let valued = roots.into_iter().next().ok_or("missing chance tree")??;
    Ok(valued.first().ok_or("missing frozen action")?.value)
}

fn compare<T: ActionEvaluator<View, usize>>(
    name: &str,
    mdp: &Mdp,
    rows: &[Row],
    weights: &[f64],
    target: &mut T,
) -> Result<Vec<f64>>
where
    T::Error: std::error::Error + 'static,
{
    let obs = Discrete::new(1, [0, 1]);
    let queries = [0, 1].each_ref().map(|action| ActionQuery {
        seed: 0,
        observation: &obs,
        action: Some(action),
    });
    let estimates = target.evaluate_actions(&queries)?;
    let [first, second] = estimates.as_slice() else {
        return Err("missing estimate".into());
    };
    let initial = View::new(mdp.start(), [0]);
    let entry = target.evaluate_actions(&[ActionQuery {
        seed: 0,
        observation: &initial,
        action: Some(&0),
    }])?;
    let entry = entry.first().ok_or("missing entry estimate")?;
    let current = entry.value;
    let enter = TrainingTargets {
        policy: vec![(0, 1.)],
        value: Some(current),
    };
    let pi = TrainingTargets {
        policy: vec![(0, first.probability), (1, second.probability)],
        value: Some(first.value),
    };
    let policy = mdp.mixture_from_targets([(0, &enter), (1, &pi)])?;
    let exact = mdp.evaluate_mixture(&policy, GAMMA, 2)?;
    let start = exact.first().ok_or("missing start value")?;
    let control = tree_value(&mdp.policy_model(&policy)?, mdp.start(), GAMMA)?;
    if (control - start).abs() > 1e-10 {
        return Err(format!("{name}, policy tree estimate {control} differs from {start}").into());
    }

    // Process two live queries at a time, while keeping the likelihood recorded in each row.
    let cfg = TraceConfig {
        gamma: GAMMA,
        batch_limit: NonZeroUsize::new(2),
        ..Default::default()
    };
    let tree = reanalyze_returns(rows, target, cfg, |_| None)?;
    let retrace = reanalyze_returns(rows, target, cfg, |info| Some(info.probability))?;
    let behavior = [[1., 0.], [0.5, 0.5], [0., 0.]];
    let v = [current, first.value, 0.];
    let q = |s, a| match (s, a) {
        (0, 0) => entry.q,
        (1, 0) => first.q,
        (1, 1) => second.q,
        _ => f64::NAN,
    };
    let tree_model = mdp.tree_backup_model(&policy, &behavior, &v, GAMMA, q)?;
    let retrace_model = mdp.retrace_model(&policy, &behavior, &v, GAMMA, q)?;
    for (rule, values, model) in [
        ("Tree Backup", &tree, &tree_model),
        ("Retrace", &retrace, &retrace_model),
    ] {
        // Only the following decision contributes a correction to the value of the first action.
        let c = model.evaluate_policy(&[Some(0), Some(0), None], cfg.lambda, 1)?;
        let action_value = |delta: f64| {
            mdp.action_value(
                0,
                0,
                GAMMA,
                &[current, first.value + cfg.lambda * delta, 0.],
            )
        };
        let expected = action_value(*c.get(1).ok_or("missing action correction")?)?;
        let searched = action_value(tree_value(model, 1, cfg.lambda)?)?;
        let mean: f64 = values
            .iter()
            .step_by(2)
            .zip(weights)
            .map(|(v, w)| v * w)
            .sum();
        println!(
            "{name}, {rule}, target probability {:.6}, start returns {:?}, mean {mean:.6}, exact {expected:.6}, searched {searched:.6}, policy {start:.6}",
            first.probability,
            values.iter().step_by(2).collect::<Vec<_>>()
        );
        if (mean - expected).abs() > 1e-10 || (searched - expected).abs() > 1e-10 {
            return Err("mean disagrees with the complete correction tree".into());
        }
        if first.q == 4. && second.q == 2. && (mean - start).abs() > 1e-10 {
            return Err("exact estimates disagree with the control policy".into());
        }
    }
    // Current-action clipping changes the distribution for a state target. Integrate the omitted mass at the frozen state baseline.
    let state = reanalyze_vtrace(rows, target, cfg, |info| info.probability)?;
    let actual = state
        .iter()
        .step_by(2)
        .zip(weights)
        .map(|(a, w)| a.target * w)
        .sum::<f64>();
    let clipped = first.value
        + first.probability.min(0.5) * (4. - first.value)
        + second.probability.min(0.5) * (2. - first.value);
    let reference = 1. + GAMMA * clipped;
    let trace = mdp.vtrace_model(&policy, &behavior, &v, GAMMA)?;
    let advantages = trace.evaluate_policy(&[Some(0), Some(0), None], cfg.lambda, 2)?;
    let exact_trace = current + advantages.first().ok_or("missing correction")?;
    let search_trace = current + tree_value(&trace, mdp.start(), cfg.lambda)?;
    println!(
        "{name}, V-trace, replay {actual:.6}, exact {exact_trace:.6}, searched {search_trace:.6}, policy {control:.6}"
    );
    if [actual, exact_trace, search_trace]
        .into_iter()
        .any(|x| (x - reference).abs() > 1e-10)
    {
        return Err(format!("V-trace differs from its clipped tree {reference}").into());
    }
    // Freeze pi and mu. Iterate only the two critic baselines. The fixed point is a different tree from the single update above.
    let (mass, shared) = pi.normalized_overlap(&[0.5, 0.5])?;
    let overlap = mdp.mixture_from_targets([(0, &enter), (1, &shared)])?;
    let values = mdp.evaluate_mixture(&overlap, GAMMA, 2)?;
    let fixed = values.first().ok_or("missing overlap value")?;
    let probabilities = [1., 0., first.probability, second.probability];
    let credit = mdp.compare_mixtures(&policy, &overlap, GAMMA, 2)?;
    let second = credit.states.get(1).ok_or("missing state")?;
    assert!((credit.change() - second.contribution).abs() < 1e-12);
    println!(
        "{name}, clipping effect at second decision {:+.6}",
        second.contribution
    );
    let mut critic = [0., 0.];
    for _ in 0..48 {
        let mut frozen = FrozenPolicy::from_columns(2, &probabilities, critic)?;
        let updated = reanalyze_vtrace(rows, &mut frozen, cfg, |info| info.probability)?;
        for (s, v) in critic.iter_mut().enumerate() {
            *v = updated
                .iter()
                .skip(s)
                .step_by(2)
                .zip(weights)
                .map(|(a, w)| w * a.target)
                .sum();
        }
    }
    let [prediction, last] = critic;
    if (prediction - fixed).abs() > 1e-10
        || (last - shared.evaluate(|&i| if i == 0 { 4. } else { 2. })?).abs() > 1e-10
    {
        return Err("fixed point differs from the normalized overlap policy".into());
    }
    println!(
        "{name}, overlap {mass:.6}, fixed point {prediction:.6}, exact overlap tree {fixed:.6}"
    );
    Ok(tree)
}

fn main() -> Result<()> {
    let mdp = environment()?;
    let (rows, weights) = replay(&mdp)?;
    let mut table = QTable::default();
    // Initially underestimate the stochastic branch. Tree Backup retains some of this error even with matched policies.
    table.set(1, 0, 0.)?;
    table.set(1, 1, 2.)?;
    let biased = compare(
        "biased uniform",
        &mdp,
        &rows,
        &weights,
        &mut table.policy(EpsilonGreedy::UNIFORM),
    )?;
    assert_eq!(
        biased.iter().step_by(2).copied().collect::<Vec<_>>(),
        [1.75, 3.25, 1.5]
    );
    table.set(1, 0, 4.)?;
    compare(
        "uniform",
        &mdp,
        &rows,
        &weights,
        &mut table.policy(EpsilonGreedy::UNIFORM),
    )?;
    let greedy = compare(
        "greedy",
        &mdp,
        &rows,
        &weights,
        &mut table.policy(EpsilonGreedy::GREEDY),
    )?;

    let mut model = FiniteModel::new(&mdp, GAMMA, None)?;
    let direct = compare(
        "one step",
        &mdp,
        &rows,
        &weights,
        &mut OneStep::new(&mut model),
    )?;
    assert_eq!(greedy, direct);
    // Hold the root rule fixed while replacing the source of Q.
    let rule = Rule::Boltzmann(1.5);
    let soft = compare(
        "soft table",
        &mdp,
        &rows,
        &weights,
        &mut ValuePolicy::new(&table, rule),
    )?;
    assert_eq!(
        soft,
        compare(
            "soft model",
            &mdp,
            &rows,
            &weights,
            &mut ValuePolicy::new(OneStep::new(&mut model), rule)
        )?
    );
    assert_eq!(
        soft,
        compare(
            "full tree",
            &mdp,
            &rows,
            &weights,
            &mut mdp.lookahead(GAMMA, 2, rule, None)?
        )?
    );
    // The table can learn the complete branch returns generated by the same policy.
    let mut student = QTable::default();
    let batch = rows.iter().collect::<Vec<_>>();
    let reports = student.update_returns(&batch, &soft, 1.)?;
    assert!(
        reports
            .iter()
            .zip(&soft)
            .all(|(update, t)| update.after == *t)
    );

    // Both actions have exact one-step predictions. Stop at the chance afterstate to keep its exact mean.
    let mut planner = Planner::new(model, 2);
    planner.spec.noise = Noise::Zero;
    let mut search = planner.recurrent().with_horizon(NonZeroU32::MIN);
    let searched = compare("search", &mdp, &rows, &weights, &mut search)?;

    // Only two decision states exist. Save each once and repeat the state correction without simulating another transition.
    let initial = View::new(0, [0]);
    let second = View::new(1, [0, 1]);
    let records = search
        .inspect([(0, &initial), (1, &second)], |_, out| {
            out.action_estimates()
        })?
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or("expected a decision")?;
    let mut actions = FrozenActions::from_estimates(2, records)?;
    let reused = compare("frozen search", &mdp, &rows, &weights, &mut actions)?;
    assert_eq!(searched, reused);
    let mut frozen = actions.into_policy();
    let config = TraceConfig {
        gamma: GAMMA,
        ..TraceConfig::default()
    };
    let live = reanalyze_vtrace(&rows, &mut search, config, |info| info.probability)?;
    let cached = reanalyze_vtrace(&rows, &mut frozen, config, |info| info.probability)?;
    for (a, b) in live.iter().zip(&cached) {
        assert!((a.target - b.target).abs() < 1e-12 && (a.advantage - b.advantage).abs() < 1e-12);
    }
    println!(
        "two frozen roots reproduced {} V-trace targets and advantages",
        cached.len()
    );
    Ok(())
}

#[test]
fn each_target_matches_the_exact_tree_in_expectation() {
    main().unwrap();
}
