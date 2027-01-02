//! Fixed points, convergence and greedy choices under synchronous iteration.

use super::*;

#[test]
fn every_stopping_point_agrees_with_an_equally_deep_tree() {
    let model = cycle();
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.2),
        Rule::Elite(1),
        Rule::Elite(2),
        Rule::Boltzmann(0.55),
    ] {
        for limit in [1, 2, 3, 5, 10, 30, 100] {
            let mut result = model.iterate(0.9, 1e-10, limit, rule).unwrap();
            assert!(result.sweeps <= limit);
            assert!(result.sweeps == limit || result.residual <= 1e-10);
            let layer = model.lookahead(0.9, result.sweeps + 1, rule, None).unwrap();
            assert_eq!(
                layer.source.continuation(),
                result.policy.source.continuation()
            );
            let mut residual = 0_f64;
            for state in 0..2 {
                let value = result.policy.source.continuation()[state];
                let obs = View::new(state, model.legal(state).unwrap());
                let updated = result.policy.targets(&[&obs]).unwrap()[0].value.unwrap();
                residual = residual.max((value - updated).abs());
            }
            assert_eq!(residual, result.residual);
        }
    }
    for (gamma, tolerance, limit) in [(1.1, 0., 1), (1., -1., 1), (1., f64::NAN, 1), (1., 0., 0)] {
        assert!(matches!(
            model.iterate(gamma, tolerance, limit, Rule::Visits),
            Err(Error::Iteration)
        ));
    }
    assert!(matches!(
        model.iterate(1., 1e-4, 10, Rule::Elite(3)),
        Err(Error::Policy { state: 0 })
    ));
}

#[test]
fn discounted_boltzmann_expectation_can_oscillate() {
    // At either state the better action switches and the other stays. With a two-unit gap, softmax weighting amplifies the difference between successive state values.
    let step = |i, r| vec![Branch::new(1., i, r)];
    let model = Mdp::new(
        0,
        vec![
            vec![step(1, 2.1), step(0, 0.1)],
            vec![step(0, 2.), step(1, 0.)],
        ],
    )
    .unwrap();
    let x = model
        .iterate(0.95, 1e-10, 1024, Rule::Boltzmann(1.))
        .unwrap();
    assert_eq!(x.sweeps, 1024);
    assert!(x.residual > 0.1);
    for update in [PriorUpdate::new(1.), PriorUpdate::new(1.).with_max_kl(0.05)] {
        let soft = model
            .iterate(0.95, 1e-10, 1024, update.with_value(PriorValue::Soft))
            .unwrap();
        assert!(soft.residual <= 1e-10);
        assert!(soft.sweeps < 512);
    }
    let greedy = model.value_iteration(0.95, 1e-10, 1024).unwrap();
    assert!(greedy.residual < 1e-10);
}

#[test]
fn stationary_values_match_the_solved_chance_cycle() {
    let mut branch = Branch::new(0.75, 1, 0.);
    branch.discount = 0.5;
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 0, 2.), branch],
                vec![],
                vec![Branch::new(1., 2, 0.3)],
            ],
            vec![
                vec![],
                vec![Branch::new(1., 0, 0.5)],
                vec![Branch::new(1., 2, 0.6)],
            ],
            vec![vec![], vec![], vec![]],
        ],
    )
    .unwrap();
    // The looping actions give 1/2 + 9x/40 + 27y/80 and 1/2 + 9x/10.
    // Uniform play averages each of those with a terminal payoff of 3/10 or 6/10.
    for (rule, x, y) in [
        (Rule::GREEDY, 535. / 377., 670. / 377.),
        (Rule::Visits, 1577. / 2597., 2138. / 2597.),
        (Rule::Elite(2), 1577. / 2597., 2138. / 2597.),
    ] {
        let result = model.iterate(0.9, 1e-12, 250, rule).unwrap();
        assert!(result.sweeps < 250 && result.residual <= 1e-12);
        let v = result.policy.source.continuation();
        assert!((v[0] - x).abs() < 1e-10);
        assert!((v[1] - y).abs() < 1e-10);
        assert_eq!(v[2], 0.);
        if rule == Rule::GREEDY {
            let sol = model.value_iteration(0.9, 1e-12, 250).unwrap();
            assert_eq!(
                (v, result.sweeps, result.residual),
                (sol.values.as_slice(), sol.sweeps, sol.residual)
            );
            assert_eq!(sol.actions, [Some(0), Some(1), None]);
        }
    }
}

#[test]
fn value_iteration_records_the_first_maximum_of_the_returned_layer() {
    let step = |i, r| vec![Branch::new(1., i, r)];
    let model = Mdp::new(
        0,
        vec![
            vec![vec![], step(2, 1.), step(1, 0.), step(2, 1.)],
            vec![step(0, 0.6), vec![], vec![], vec![]],
            vec![vec![]; 4],
        ],
    )
    .unwrap();
    for limit in [1, 2, 3, 4, 17] {
        let actual = model.value_iteration(1., 0., limit).unwrap();
        let fixed = model.iterate(1., 0., limit, Rule::Argmax).unwrap();
        assert_eq!(actual.values, fixed.policy.source.continuation());
        assert_eq!(actual.residual, fixed.residual);
        assert_eq!(actual.sweeps, fixed.sweeps);
        let actions = (0..3)
            .map(|state| fixed.policy.source.at(state).ok().and_then(|v| v.greedy()))
            .collect::<Vec<_>>();
        assert_eq!(actual.actions, actions);
        assert_eq!(
            actual.actions[0],
            if limit == 1 { Some(1) } else { Some(2) }
        );
        assert_eq!(actual.actions[2], None);
    }
    let overflow = Mdp::new(0, vec![vec![step(0, 1.), step(0, f64::MAX)]]).unwrap();
    assert!(matches!(
        overflow.value_iteration(1., 0., 2),
        Err(Error::NonFinite)
    ));
}

#[test]
fn discounted_soft_iteration_matches_analytic_fixed_point_and_logged_action() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    let model = Mdp::new(
        0,
        vec![vec![
            vec![Branch::new(1., 0, 0.)],
            vec![Branch::new(1., 0, 1.)],
        ]],
    )
    .unwrap();
    let rule = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
    let mut result = model.iterate(0.5, 1e-11, 60, rule).unwrap();
    let fixed = 2. * 2_f64.ln() / 3_f64.ln();
    let error = (result.policy.source.continuation()[0] - fixed).abs();
    assert!(result.residual <= 1e-11);
    assert!(error <= 2. * result.residual + 1e-14);
    let view = View::new(0, [1, 0]);
    let row = result
        .policy
        .evaluate_actions(&[ActionQuery {
            seed: 4,
            observation: &view,
            action: Some(&1),
        }])
        .unwrap()[0];
    assert!((row.value - fixed).abs() < 1.1e-11);
    assert!((row.q - (1. + 0.5 * fixed)).abs() < 1.1e-11);
    assert!((row.probability - 0.75).abs() < 1e-14);
}
