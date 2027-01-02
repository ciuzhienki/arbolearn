use super::*;

// Brute-force reference. Rebuild every target after each accepted state,
// then compare the entire continuation at every possible stopping point.
fn prefixes<R: DecisionRule<View, usize> + Clone>(model: &Mdp, rule: R, leaf: &[f64]) {
    let mut sweep = Sweep::new(model, rule.clone()).unwrap();
    let mut values = model.start_values(Some(leaf)).unwrap();
    let mut next = values.clone();
    for limit in 1..=32 {
        let mut residual = sweep.apply(&values, 0.9, &mut next).unwrap();
        if residual == 0. {
            break;
        }
        let state = values
            .iter()
            .zip(&next)
            .position(|(a, b)| (a - b).abs() == residual)
            .unwrap();
        values[state] = next[state];
        residual = sweep.apply(&values, 0.9, &mut next).unwrap();
        let got = model
            .prioritized_sweeping(0.9, 0., limit, rule.clone(), Some(leaf))
            .unwrap();
        assert_eq!(got.updates, limit);
        assert_eq!(got.policy.source.continuation(), values);
        assert_eq!(got.residual, residual);
    }
}

#[test]
fn cached_scores_agree_with_full_recomputation_at_every_limit() {
    let model = cycle();
    let leaf = [-4., 7., f64::NAN];
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.2),
        Rule::Elite(2),
        Rule::Boltzmann(0.5),
    ] {
        prefixes(&model, rule, &leaf);
    }
    for update in [
        PriorUpdate::new(0.),
        PriorUpdate::new(2.),
        PriorUpdate::new(50.)
            .with_value(PriorValue::Soft)
            .with_max_kl(0.03),
    ] {
        prefixes(&model, ActionPrior::new(update, weight), &leaf);
    }
}

#[test]
fn exact_limits_zero_discount_duplicate_outcomes_and_terminal_gaps() {
    let mut severed = Branch::new(1., 0, -1.);
    severed.discount = 0.;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![], vec![Branch::new(1., 1, 1.)]],
            vec![vec![], vec![]],
            vec![
                vec![Branch::new(0.75, 0, 0.), Branch::new(0.25, 0, 0.)],
                vec![Branch::new(1., 0, 0.)],
            ],
            vec![vec![severed], vec![]],
        ],
    )
    .unwrap();
    let run = |gamma, tol, limit| {
        model
            .prioritized_sweeping(gamma, tol, limit, Rule::GREEDY, None)
            .unwrap()
    };
    let at = run(1., 1., 10);
    assert_eq!((at.updates, at.backups, at.residual), (0, 3, 1.));
    let one = run(1., 0., 1);
    assert_eq!((one.updates, one.backups, one.residual), (1, 4, 1.));
    assert_eq!(one.policy.source.continuation(), [1., 0., 0., 0.]);
    let two = run(1., 0., 2);
    assert_eq!(two.policy.source.continuation(), [1., 0., 1., 0.]);
    let full = run(1., 0., 9);
    assert_eq!((full.updates, full.backups, full.residual), (3, 4, 0.));
    assert_eq!(full.policy.source.continuation(), [1., 0., 1., -1.]);
    let short = run(0., 0., 9);
    assert_eq!((short.updates, short.backups, short.residual), (2, 3, 0.));
    let update = PriorUpdate::new(2.).with_value(PriorValue::Soft);
    prefixes(
        &model,
        ActionPrior::new(update, weight),
        &[2., f64::NAN, -3., 2.],
    );
}

#[test]
fn self_loop_refreshes_itself_and_can_resume_without_a_horizon() {
    let model = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, 1.)]]]).unwrap();
    let run = |leaf, limit| {
        model
            .prioritized_sweeping(0.5, 1e-9, limit, Rule::GREEDY, leaf)
            .unwrap()
    };
    let one = run(None, 4);
    assert_eq!((one.updates, one.backups, one.residual), (4, 5, 0.0625));
    let second = run(Some(one.policy.source.continuation()), 99);
    let full = run(None, 99);
    assert_eq!(one.updates + second.updates, full.updates);
    assert_eq!(
        second.policy.source.continuation(),
        full.policy.source.continuation()
    );
    assert_eq!(second.residual, full.residual);
    assert!(full.residual <= 1e-9);
    assert_eq!(
        full.policy.source.continuation(),
        model.value_iteration(0.5, 1e-9, 99).unwrap().values
    );
}

#[test]
fn checked_priority_inputs_and_nonfinite_recomputations() {
    let model = cycle();
    let check = |gamma, tol, limit, leaf| {
        model
            .prioritized_sweeping(gamma, tol, limit, Rule::GREEDY, leaf)
            .unwrap_err()
    };
    for (g, t, l) in [
        (f64::NAN, 0., 4),
        (1.1, 0., 1),
        (0., f64::INFINITY, 2),
        (1., -0.1, 2),
        (1., 0., 0),
    ] {
        assert_eq!(check(g, t, l, None), Error::Iteration);
    }
    assert_eq!(check(1., 0., 4, Some(&[1.])), Error::Shape);
    assert_eq!(
        check(1., 0., 4, Some(&[1., f64::NAN, 0.])),
        Error::NonFinite
    );
    assert_eq!(
        model
            .prioritized_sweeping(1., 0., 1, Rule::Elite(3), None)
            .unwrap_err(),
        Error::Policy { state: 0 }
    );
    let overflow = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, f64::MAX)]]]).unwrap();
    assert_eq!(
        overflow
            .prioritized_sweeping(1., 0., 1, Rule::GREEDY, None)
            .unwrap_err(),
        Error::NonFinite
    );
}

#[test]
fn sparse_chain_is_linear_in_live_backups() {
    let n = 257;
    let mut rows: Vec<_> = (1..=n)
        .map(|i| vec![vec![Branch::new(1., i, f64::from(i == n))]])
        .collect();
    rows.push(vec![vec![]]);
    let model = Mdp::new(0, rows).unwrap();
    let result = model
        .prioritized_sweeping(1., 0., n, Rule::GREEDY, None)
        .unwrap();
    let dense = model.value_iteration(1., 0., n).unwrap();
    assert_eq!(result.policy.source.continuation(), dense.values);
    assert_eq!(
        (result.updates, result.backups, result.residual),
        (n, 2 * n - 1, 0.)
    );
    assert_eq!(dense.sweeps, n);
}
