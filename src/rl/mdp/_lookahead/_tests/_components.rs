use super::*;

fn checked<R: DecisionRule<View, usize> + Clone>(
    model: &Mdp,
    rule: R,
    gamma: f64,
    limit: usize,
    leaf: Option<&[f64]>,
) -> TopologicalIteration<R> {
    let result = model
        .topological_iteration(gamma, 1e-10, limit, rule.clone(), leaf)
        .unwrap();
    let mut full = Sweep::new(model, rule).unwrap();
    let mut next = vec![0.; model.states()];
    let error = full
        .apply(result.policy.source.continuation(), gamma, &mut next)
        .unwrap();
    assert_eq!(result.residual, error);
    result
}

fn compare_cycle<R: DecisionRule<View, usize> + Clone>(model: &Mdp, rule: R) {
    for limit in [1, 2, 3, 5, 50] {
        let result = checked(model, rule.clone(), 0.92, limit, None);
        let dense = model.iterate(0.92, 1e-10, limit, rule.clone()).unwrap();
        assert_eq!((result.components, result.largest), (1, 2));
        assert_eq!(
            result.policy.source.continuation(),
            dense.policy.source.continuation()
        );
        assert_eq!(result.sweeps, dense.sweeps);
        assert_eq!(result.updates, 2 * dense.sweeps);
        assert_eq!(result.backups, result.updates + 2);
        assert_eq!(result.residual, dense.residual);
    }
}

#[test]
fn single_component_is_the_dense_solver_including_arbitrary_prior_weights() {
    let model = cycle();
    for rule in [
        Rule::GREEDY,
        Rule::Visits,
        Rule::Argmax,
        Rule::Boltzmann(0.3),
        Rule::EpsilonGreedy(0.7),
    ] {
        compare_cycle(&model, rule);
    }
    let prior = PriorUpdate::new(1.3)
        .with_value(PriorValue::Soft)
        .with_max_kl(0.1);
    compare_cycle(&model, ActionPrior::new(prior, weight));
}

#[test]
fn solve_downstream_cycles_before_both_arms_and_keep_their_residuals() {
    // Initial state 3 branches through 0 and 4 into 2 <-> 5. State 1 is
    // terminal, 6 and 7 are disconnected. A zero discount cuts the 5 -> 3 link.
    let step = |next, reward| Branch::new(1., next, reward);
    let model = Mdp::new(
        3,
        vec![
            vec![vec![step(2, 0.)]],
            vec![vec![]],
            vec![vec![step(5, 1.)]],
            vec![vec![Branch::new(0.5, 0, 2.), Branch::new(0.5, 4, -1.)]],
            vec![vec![step(5, 0.)]],
            vec![vec![
                Branch::new(0.5, 2, 2.),
                Branch {
                    discount: 0.,
                    ..Branch::new(0.5, 3, 0.)
                },
            ]],
            vec![vec![step(6, 1.)]],
            vec![vec![step(1, 2.)]],
        ],
    )
    .unwrap();
    let leaf = [10., f64::NAN, -2., 3., 5., 11., 7., -3.];
    let one = checked(&model, Rule::GREEDY, 0.5, 1, Some(&leaf));
    assert_eq!((one.components, one.largest, one.sweeps), (6, 2, 1));
    assert_eq!((one.updates, one.backups), (7, 10));
    assert_eq!(
        one.policy.source.continuation(),
        [3.25, 0., 6.5, 1.375, 0.25, 0.5, 4.5, 2.]
    );
    assert!(one.residual > 1.);
    let full = checked(&model, Rule::GREEDY, 0.5, 100, None);
    assert!(full.residual <= 1e-10);
    let dense = model.value_iteration(0.5, 1e-10, 100).unwrap();
    for (x, y) in full.policy.source.continuation().iter().zip(dense.values) {
        assert!((x - y).abs() < 4e-10);
    }
    let short = checked(&model, Rule::Visits, 0., 1, Some(&leaf));
    assert_eq!(
        (
            short.components,
            short.largest,
            short.backups,
            short.residual
        ),
        (7, 1, 7, 0.)
    );
}

#[test]
fn long_acyclic_search_costs_one_backup_per_live_state() {
    // The terminal is at the beginning, so the transpose DFS needs a long stack.
    let n = 20_000;
    let mut rows = vec![vec![vec![]]];
    for i in 0..n {
        rows.push(vec![vec![Branch::new(1., i, 1.)]]);
    }
    let model = Mdp::new(n, rows).unwrap();
    let result = checked(&model, Rule::GREEDY, 1., 1, None);
    assert_eq!(
        (result.components, result.largest, result.backups),
        (n, 1, n)
    );
    assert_eq!(result.residual, 0.);
    for (i, &v) in result.policy.source.continuation().iter().enumerate() {
        assert_eq!(v, i as f64);
    }
}

#[test]
fn malformed_inputs_and_overflow_return_the_shared_errors() {
    let model = cycle();
    let err = |gamma, tol, limit, leaf| {
        model
            .topological_iteration(gamma, tol, limit, Rule::Argmax, leaf)
            .unwrap_err()
    };
    assert_eq!(err(-0.1, 0., 1, None), Error::Iteration);
    assert_eq!(err(0., f64::NAN, 1, None), Error::Iteration);
    assert_eq!(err(0., 0., 0, None), Error::Iteration);
    assert_eq!(err(0., 0., 1, Some(&[])), Error::Shape);
    assert_eq!(err(1., 0., 1, Some(&[0., f64::NAN, 0.])), Error::NonFinite);
    let large = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, f64::MAX)]],
            vec![vec![Branch::new(1., 2, f64::MAX)]],
            vec![vec![]],
        ],
    )
    .unwrap();
    assert_eq!(
        large
            .topological_iteration(1., 0., 1, Rule::Visits, None)
            .unwrap_err(),
        Error::NonFinite
    );
}
