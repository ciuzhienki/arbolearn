//! Exercise the solver through its standalone public interface.

use arbolearn_mdp::{Branch, Error, Mdp};

#[test]
fn greedy_scans_keep_the_first_legal_zero_even_after_reordering_proposals() {
    let constant = |reward| {
        vec![Branch {
            discount: 0.,
            ..Branch::new(1., 2, reward)
        }]
    };
    let table = Mdp::new(
        0,
        vec![
            vec![vec![], constant(-0.), vec![], constant(0.)],
            vec![constant(1.), vec![], vec![], vec![]],
            vec![vec![]; 4],
        ],
    )
    .unwrap()
    .restrict(|s, actions| {
        match s {
            0 => actions.extend([3, 1, 3]),
            1 => actions.push(0),
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(table.legal(0), Some([1, 3].as_slice()));
    for solve in [
        Mdp::value_iteration,
        Mdp::dense_value_iteration,
        Mdp::screened_value_iteration,
    ] {
        let result = solve(&table, 0.95, 0., 64).unwrap();
        assert_eq!(result.actions, [Some(1), Some(0), None]);
        assert_eq!(result.values[0].to_bits(), (-0_f64).to_bits());
        assert_eq!(result.values[2].to_bits(), 0_f64.to_bits());
    }
}

#[test]
fn greedy_scans_report_overflow_of_a_losing_score() {
    let table = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 0, 0.)],
                vec![Branch::new(1., 1, -f64::MAX)],
            ],
            vec![vec![Branch::new(1., 2, -f64::MAX)], vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    for solve in [
        Mdp::value_iteration,
        Mdp::dense_value_iteration,
        Mdp::screened_value_iteration,
    ] {
        assert_eq!(solve(&table, 1., 0., 64), Err(Error::NonFinite));
    }
}

#[test]
fn biased_mass_is_never_used_as_a_normalized_law() {
    let edges = vec![
        Branch::new(0.5, 1, 1e12),
        Branch::new(0.5 - 5e-11, 1, 1e12 + 1.),
    ];
    let states = vec![vec![edges], vec![vec![]]];
    assert_eq!(
        Mdp::from_normalized(0, states.clone()).err(),
        Some(Error::Distribution {
            state: 0,
            action: 0
        })
    );
    let table = Mdp::new(0, states).unwrap();
    assert_eq!(
        table.action_value(0, 0, 1., &[0., f64::NAN]),
        Ok(1e12 + 0.5)
    );
    assert_eq!(table.action_value(0, 0, 1., &[0.]), Err(Error::Shape));
    assert_eq!(
        table.action_value(0, 0, 2., &[0., 0.]),
        Err(Error::Iteration)
    );
    assert_eq!(table.action_value(1, 0, 1., &[0., 0.]), Err(Error::Action));
}

#[test]
fn count_ratios_keep_their_bits_at_the_exact_rounding_boundary() {
    let half = 0.5 * f64::EPSILON;
    let small = f64::from_bits(1);
    for (weights, accepted) in [
        (vec![1., half], true),
        (vec![1., half, small], false),
        (vec![1. - half, 0.], true),
        (vec![1. - f64::EPSILON, 0.], false),
        (vec![0.1; 10], true),
        (vec![1. / 3.; 3], true),
        (vec![0.; 3], false),
    ] {
        let mut edges: Vec<_> = weights.iter().map(|&p| Branch::new(p, 0, 1.)).collect();
        for _ in 0..edges.len() {
            let result = Mdp::from_normalized(0, vec![vec![edges.clone()]]);
            assert_eq!(result.is_ok(), accepted);
            if let Ok(model) = result {
                let kept = model.outcomes(0, 0).unwrap();
                if kept.len() == 1 {
                    assert_eq!(kept[0].probability, 1.);
                } else {
                    assert_eq!(kept, edges);
                }
            }
            edges.rotate_left(1);
        }
    }
}

#[test]
fn restrictions_keep_terminals_and_cannot_reactivate_a_masked_action() {
    let row = vec![vec![Branch::new(1., 0, 1.)], vec![Branch::new(1., 1, 4.)]];
    let task = Mdp::new(0, vec![row, vec![vec![]; 2]]).unwrap();
    let restricted = task.policy_union(&[[Some(1), None]]).unwrap();
    assert_eq!(restricted.legal(0), Some([1].as_slice()));
    assert_eq!(restricted.outcomes(0, 0), None);
    assert!(std::ptr::eq(
        task.outcomes(0, 1).unwrap(),
        restricted.outcomes(0, 1).unwrap()
    ));
    for choices in [[vec![], vec![]], [vec![0], vec![]], [vec![1], vec![1]]] {
        assert_eq!(
            restricted
                .restrict(|s, slots| {
                    slots.extend_from_slice(&choices[s]);
                    Ok(())
                })
                .err(),
            Some(Error::Action)
        );
    }
    for solve in [
        Mdp::value_iteration,
        Mdp::screened_value_iteration,
        Mdp::dense_value_iteration,
    ] {
        let answer = solve(&restricted, 0.9, 0., 80).unwrap();
        assert_eq!(answer.values, [4., 0.]);
        assert_eq!(answer.actions, [Some(1), None]);
        assert_eq!(answer.sweeps, 1);
        assert_eq!(answer.residual, 0.);
    }
}
