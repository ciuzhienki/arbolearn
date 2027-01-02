use super::*;

#[test]
fn mixed_root_values_are_search_policy_expectations_in_fixed_coordinates() -> Result<()> {
    let mut inputs = Inputs::parse(serde_json::from_value(row("children")?)?)?;
    let rule = Rule::Boltzmann(0.55);
    inputs.policy_targets(rule.into())?;
    let held = inputs
        .record
        .test
        .iter()
        .map(|c| c.target.info.clone())
        .collect::<Vec<_>>();
    let values = inputs.schedule.examples.clone();
    for (name, label) in [
        ("--root-value-target policy", RootLabel::Policy),
        ("--root-value-target uniform", RootLabel::Uniform),
        ("--root-value-target optimal", RootLabel::Optimal),
        ("--root-value-temperature 0.55", RootLabel::Fixed(rule)),
        (
            "--root-value-epsilon 0.5",
            RootLabel::Fixed(Rule::EpsilonGreedy(0.5)),
        ),
    ] {
        let args = args(&format!("a --root-value-weight 0.25 {name}"));
        assert_eq!(
            Options::parse(&args, CPU)?.objective.root_label,
            Some(label)
        );
        inputs.root_targets(label, rule.into())?;
        for case in &inputs.record.training {
            let sign = if case.root.state.to_move() == 0 {
                1.
            } else {
                -1.
            };
            let expected = match label {
                RootLabel::Optimal => f64::from(case.best),
                RootLabel::Uniform => {
                    case.outcomes
                        .iter()
                        .map(|&(_, x)| f64::from(x))
                        .sum::<f64>()
                        / case.outcomes.len() as f64
                }
                RootLabel::Fixed(Rule::EpsilonGreedy(_)) => {
                    let mean = case
                        .outcomes
                        .iter()
                        .map(|&(_, x)| f64::from(x))
                        .sum::<f64>()
                        / case.outcomes.len() as f64;
                    (mean + f64::from(case.best)) * 0.5
                }
                RootLabel::Policy | RootLabel::Fixed(_) => case
                    .target
                    .info
                    .policy
                    .iter()
                    .map(|&(a, p)| {
                        let score = case.outcomes.iter().find(|&&(b, _)| a == b).unwrap().1;
                        p * f64::from(score)
                    })
                    .sum(),
            };
            assert!((case.target.info.value.unwrap().0 - sign * expected).abs() < 1e-12);
        }
        assert!(
            held.iter()
                .eq(inputs.record.test.iter().map(|c| &c.target.info))
        );
        assert_eq!(values, inputs.schedule.examples);
    }
    Ok(())
}

#[test]
fn mixing_changes_only_the_sampled_value_rows() -> Result<()> {
    let cfg = "--root-value-weight 0.1 --root-value-balance 0.75";
    for bad in [
        "--root-value-epsilon 0.25 --require-exact",
        "--root-value-balance 0.1",
        "--root-value-weight 0.1 --root-value-temperature 0",
        "--root-value-weight 0.1 --root-value-balance NaN",
        "--root-value-weight 0.1 --root-value-epsilon -1",
        "--root-value-weight 0.1 --root-value-epsilon 0.6 --root-value-target policy",
        "--root-value-weight 0.1 --root-value-balance 0.5 --require-exact",
    ] {
        assert!(
            Options::parse(&args(&format!("a {bad}")), CPU).is_err(),
            "{bad}"
        );
    }
    let options = args(&format!("a {cfg} --root-value-epsilon 0.3"));
    assert_eq!(Options::parse(&options, CPU)?.objective.balance, Some(0.75));
    let mut inputs = Inputs::parse(serde_json::from_value(row("children")?)?)?;
    let policy = inputs.schedule.policy.clone();
    let original = inputs.schedule.value.clone();
    let examples = inputs.schedule.examples.clone();
    inputs.balance(0.1, 0., Rule::GREEDY.into())?;
    assert_eq!(inputs.schedule.value, original);
    inputs.balance(0.1, 0.75, Rule::EpsilonGreedy(0.3).into())?;
    assert_eq!(inputs.schedule.policy, policy);
    assert_eq!(inputs.schedule.examples, examples);
    Ok(())
}

#[test]
fn optimality_changes_policy_scores_without_changing_the_critic() -> Result<()> {
    for invalid in [
        "--target-optimality 1",
        "--target-epsilon 0.1 --target-optimality 0.1",
        "--target-temperature 1 --target-optimality -0.1",
        "--target-temperature 1 --target-optimality 1.1",
        "--target-temperature 1 --target-optimality NaN",
        "--target-temperature 1 --target-optimality 0.1 --target-optimality 0.2",
        "--target-temperature 1 --target-optimality 0.5 --require-exact",
    ] {
        assert!(
            Options::parse(&args(&format!("a {invalid}")), CPU).is_err(),
            "{invalid}"
        );
    }
    // Exercise a winning root with two tied moves and a drawing root.
    for player in [0, 1] {
        for outcomes in [vec![(0, 1), (1, -1), (2, 0), (3, 1)], vec![(0, 0), (1, -1)]] {
            let start = Othello::new();
            let state = Othello::from_parts(start.own(), start.opp(), player, 0);
            let case = Case::solved(state, Vec::new(), outcomes).unwrap();
            for w in [0., 0.25, 1.] {
                let args = args(&format!(
                    "a --target-optimality {w} --target-temperature 0.5"
                ));
                let label = Options::parse(&args, CPU)?.objective.policy.unwrap();
                let result = label.targets(&case)?;
                let weights: Vec<_> = case
                    .outcomes
                    .iter()
                    .map(|&(_, v)| {
                        let regret = f64::from(case.best - v);
                        let missed = f64::from(case.best != v);
                        (-2. * ((1. - w) * regret + 2. * w * missed)).exp()
                    })
                    .collect();
                let total = weights.iter().sum::<f64>();
                let mut expected = 0.;
                for ((&(a, p), &(action, v)), mass) in
                    result.policy.iter().zip(&case.outcomes).zip(weights)
                {
                    assert_eq!(a, action);
                    assert!((p - mass / total).abs() < 1e-14);
                    expected += f64::from(v) * mass / total;
                }
                assert!((result.value.unwrap().of(player) - expected).abs() < 1e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn optimality_flows_through_the_root_policy_and_keeps_evaluation_labels() -> Result<()> {
    let mut inputs = Inputs::parse(serde_json::from_value(row("children")?)?)?;
    let held = inputs
        .record
        .test
        .iter()
        .map(|c| c.target.info.clone())
        .collect::<Vec<_>>();
    let flags = args(
        "a --target-temperature 1 --target-optimality 1 --root-value-weight 0.1 --root-value-target policy --root-value-balance 0.1",
    );
    let options = Options::parse(&flags, CPU)?;
    inputs.relabel(options.objective)?;
    for c in &inputs.record.training {
        let y = &c.target.info;
        let value: f64 = y
            .policy
            .iter()
            .zip(&c.outcomes)
            .map(|(&(_, p), &(_, v))| p * f64::from(v))
            .sum();
        assert!((y.value.unwrap().of(c.root.state.to_move()) - value).abs() < 1e-12);
    }
    assert!(
        held.iter()
            .eq(inputs.record.test.iter().map(|c| &c.target.info))
    );
    Ok(())
}

#[test]
fn balancing_rebuilds_the_value_views_for_the_actual_sample_ids() -> Result<()> {
    for name in ["d4-cycle", "d4-balanced"] {
        let mut inputs = Inputs::parse(serde_json::from_value(row("children")?)?)?;
        inputs.schedule.set_views(Some(name))?;
        let maps = |schedule: &Schedule| {
            (0..schedule.policy.len())
                .map(|i| schedule.augment.maps(i).unwrap().unwrap())
                .collect::<Vec<_>>()
        };
        let before = maps(&inputs.schedule);
        let old_ids = inputs.schedule.value.clone();
        inputs.balance(0.1, 0.75, Rule::EpsilonGreedy(0.3).into())?;
        assert_ne!(old_ids, inputs.schedule.value);
        let current = maps(&inputs.schedule);
        assert!(before.iter().zip(&current).all(|([p, _], [q, _])| p == q));
        inputs.schedule.set_views(Some(name))?;
        assert_eq!(maps(&inputs.schedule), current);
        assert_ne!(before, current);
    }
    Ok(())
}

#[test]
fn a_single_critic_can_learn_an_independent_root_readout() -> Result<()> {
    let mut inputs = Inputs::parse(serde_json::from_value(row("roots")?)?)?;
    let flags = args("a --root-value-epsilon 0.25");
    let objective = Options::parse(&flags, CPU)?.objective;
    let policy = inputs
        .record
        .training
        .iter()
        .map(|c| c.target.info.policy.clone())
        .collect::<Vec<_>>();
    let test = inputs
        .record
        .test
        .iter()
        .map(|c| c.target.info.clone())
        .collect::<Vec<_>>();
    inputs.relabel(objective)?;
    let expected = PolicyLabel::from(Rule::EpsilonGreedy(0.25));
    let mut changed = false;
    for (case, original) in inputs.record.training.iter().zip(policy) {
        assert_eq!(case.target.info.policy, original);
        assert_eq!(case.target.info.value, expected.targets(case)?.value);
        changed |= case.target.info.value != PolicyLabel::from(Rule::GREEDY).targets(case)?.value;
    }
    assert!(changed);
    assert!(
        test.iter()
            .eq(inputs.record.test.iter().map(|c| &c.target.info))
    );
    assert!(
        inputs
            .schedule
            .labels(&inputs.record.training, 0)?
            .values
            .is_none()
    );
    let mixed = args("a --root-value-weight 0.3");
    assert!(
        inputs
            .relabel(Options::parse(&mixed, CPU)?.objective)
            .is_err()
    );
    for source in ["children", "separate"] {
        let mut other = Inputs::parse(serde_json::from_value(row(source)?)?)?;
        assert!(other.relabel(objective).is_err());
    }
    Ok(())
}
