//! Model errors use the same return decomposition as changing actions.

use super::*;

#[test]
fn dynamics_are_a_choice_between_two_outcome_rows() {
    // Use a separate model with one action per live state. The chosen
    // branches have different support, rewards, discounts and cycles.
    let rows = [
        vec![branch(1., 1, -4., 0.75)],
        vec![branch(0.5, 0, -1., 1.), branch(0.5, 2, 0., 0.)],
        vec![],
    ];
    let a = task();
    let b = Mdp::new(1, rows.iter().map(|row| vec![row.clone()]).collect()).unwrap();
    let choices = rows
        .into_iter()
        .enumerate()
        .map(|(s, row)| vec![a.outcomes(s, 0).unwrap_or_default().to_vec(), row])
        .collect();
    let menu = Mdp::new(1, choices).unwrap();
    let fixed = [Some(0), Some(0), None];
    for gamma in [0., 0.75, 1.] {
        for steps in [1, 2, 5, 30] {
            let actual = a.compare_dynamics(&b, &fixed, gamma, steps).unwrap();
            let expected = menu
                .compare_policies(&fixed, &[Some(1), Some(1), None], gamma, steps)
                .unwrap();
            assert_eq!(actual, expected);
            assert!(actual.residual().abs() < 1e-12);
            assert_eq!(actual.states[2], StateContribution::default());
        }
    }
}

#[test]
fn unseen_branch_changes_future_exposure() {
    let model = |probability, reward| {
        Mdp::new(
            0,
            vec![
                vec![vec![
                    branch(probability, 1, 0., 0.5),
                    branch(1. - probability, 2, 0., 1.),
                ]],
                vec![vec![branch(1., 2, reward, 1.)]],
                vec![vec![]],
            ],
        )
        .unwrap()
    };
    let a = model(0., -8.);
    let b = model(0.5, -12.);
    let fixed = [Some(0), Some(0), None];
    let forward = a.compare_dynamics(&b, &fixed, 0.5, 2).unwrap();
    assert_eq!(forward.change(), -1.5);
    assert_eq!(forward.states[0].contribution, -1.);
    assert_eq!(forward.states[1].discounted_visits, 0.125);
    assert_eq!(forward.states[1].contribution, -0.5);
    let reverse = b.compare_dynamics(&a, &fixed, 0.5, 2).unwrap();
    assert_eq!(reverse.change(), 1.5);
    assert_eq!(reverse.states[0].contribution, 1.5);
    assert_eq!(reverse.states[1], StateContribution::default());
    let short = a.compare_dynamics(&b, &fixed, 1., 1).unwrap();
    assert_eq!(short.change(), 0.);
    assert_eq!(short.states[1], StateContribution::default());
}

#[test]
fn checks_shared_state_ids_and_both_policies() {
    let task = task();
    let fixed = [Some(0), Some(0), None];
    let row = vec![vec![Branch::new(1., 0, 0.)]];
    let model = |start, n| Mdp::new(start, vec![row.clone(); n]).unwrap();
    assert_eq!(
        task.compare_dynamics(&model(0, 3), &fixed, 1., 1),
        Err(Error::Start)
    );
    assert_eq!(
        task.compare_dynamics(&model(1, 2), &fixed, 1., 1),
        Err(Error::Shape)
    );
    assert_eq!(
        task.compare_dynamics(&model(1, 3), &fixed, 1., 1),
        Err(Error::Policy { state: 2 })
    );
}
