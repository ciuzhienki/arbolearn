mod _dynamics;
mod _starts;

use super::*;
use crate::rl::mdp::Branch;

fn branch(p: f64, next: usize, reward: f64, discount: f64) -> Branch {
    Branch {
        probability: p,
        next,
        reward,
        discount,
    }
}

fn task() -> Mdp {
    Mdp::new(
        1,
        vec![
            vec![vec![branch(1., 0, 1., 0.5)], vec![branch(1., 2, 3., 1.)]],
            vec![
                vec![branch(0.25, 1, -2., 1.), branch(0.75, 0, 1., 0.75)],
                vec![branch(0.5, 2, -1., 0.9), branch(0.5, 0, 2., 0.)],
            ],
            vec![vec![], vec![]],
        ],
    )
    .unwrap()
}

#[test]
fn continuing_the_baseline_matters_even_after_the_candidate_has_stopped() {
    let task = task();
    let old = [Some(0), Some(0), None];
    let new = [Some(1), Some(1), None];
    for gamma in [0., 0.83, 1.] {
        for steps in [0, 1, 2, 3, 130, 1024] {
            let comparison = task.compare_policies(&old, &new, gamma, steps).unwrap();
            assert_eq!(
                comparison.baseline,
                task.evaluate_policy(&old, gamma, steps).unwrap()[1]
            );
            assert_eq!(
                comparison.candidate,
                task.evaluate_policy(&new, gamma, steps).unwrap()[1]
            );
            assert_eq!(comparison.states[1].discounted_visits, f64::from(steps > 0));
            // Subtracting two rounded totals can differ from the compensated local advantage.
            let scale = comparison
                .baseline
                .abs()
                .max(comparison.candidate.abs())
                .max(1.);
            let bound = 4. * f64::EPSILON * scale;
            assert!((comparison.states[1].contribution - comparison.change()).abs() <= bound);
            assert_eq!(comparison.states[0], StateContribution::default());
            assert_eq!(comparison.states[2], StateContribution::default());
            assert!(comparison.residual().abs() <= bound);
        }
    }
}

const BASE: [[f64; 2]; 3] = [[0.25, 0.75], [0.75, 0.25], [0.; 2]];
const NEW: [[f64; 2]; 3] = [[0.625, 0.375], [0.5, 0.5], [0.; 2]];

// Enumerate complete paths. Follow NEW before the intervention and BASE afterwards.
// At the intervention, use NEW only for the named state, or BASE everywhere.
fn hybrid(
    task: &Mdp,
    state: usize,
    steps: usize,
    at: usize,
    replace: Option<usize>,
    gamma: f64,
) -> f64 {
    if steps == 0 {
        return 0.;
    }
    let policy = if steps > at || (steps == at && replace == Some(state)) {
        NEW
    } else {
        BASE
    };
    let mut value = 0.;
    for &action in task.legal(state).unwrap() {
        for b in task.outcomes(state, action).unwrap() {
            let child = hybrid(task, b.next, steps - 1, at, replace, gamma);
            value +=
                policy[state][action] * b.probability * (b.reward + gamma * b.discount * child);
        }
    }
    value
}

#[test]
fn state_credit_matches_independent_policy_interventions_on_complete_trees() {
    let task = task();
    for gamma in [0., 0.875, 1.] {
        for steps in 0..=7 {
            let report = task.compare_mixtures(&BASE, &NEW, gamma, steps).unwrap();
            assert_eq!(report.baseline, hybrid(&task, 1, steps, steps, None, gamma));
            assert_eq!(report.candidate, hybrid(&task, 1, steps, 0, None, gamma));
            for (s, row) in report.states.iter().enumerate() {
                let mut expected = 0.;
                for at in 1..=steps {
                    let run = |replace| hybrid(&task, 1, steps, at, replace, gamma);
                    expected += run(Some(s)) - run(None);
                }
                assert!(
                    (row.contribution - expected).abs() < 1e-13,
                    "steps={steps}, state={s}"
                );
            }
            assert!(report.residual().abs() < 1e-13);
        }
    }
}

#[test]
fn stationary_cycles_and_partial_blocks_count_the_discounted_visits() {
    let cycle = Mdp::new(
        0,
        vec![vec![
            vec![branch(1., 0, 2., 1.)],
            vec![branch(1., 0, -1., 1.)],
        ]],
    )
    .unwrap();
    let a = [Some(0)];
    let b = [Some(1)];
    for steps in [0, 1, 2, 15, 16, 17, 255, 256, 257, 999] {
        for gamma in [0., 0.67, 1.] {
            let result = cycle.compare_policies(&a, &b, gamma, steps).unwrap();
            let visits = (0..steps).fold(0., |v, _| 1. + gamma * v);
            assert!((result.states[0].discounted_visits - visits).abs() < 1e-12);
            assert!((result.states[0].contribution + 3. * visits).abs() < 1e-12);
            assert!(result.residual().abs() < 1e-12);
            let same = cycle.compare_policies(&a, &a, gamma, steps).unwrap();
            assert_eq!(same.states[0].contribution, 0.);
            let mixed = cycle
                .compare_mixtures(&[[1., 0.]], &[[0., 1. - 1e-12]], gamma, steps)
                .unwrap();
            assert_eq!(mixed, result);
        }
    }
    assert_eq!(
        cycle
            .compare_policies(&a, &b, 0., usize::MAX)
            .unwrap()
            .change(),
        -3.
    );
}

#[test]
fn masks_probabilities_discounts_and_finite_changes_are_checked() {
    let task = task();
    for row in [[-1., 2.], [f64::NAN, 1.], [0., 0.], [0., 1.1]] {
        assert_eq!(
            task.compare_mixtures(&[row, BASE[1], BASE[2]], &NEW, 1., 0),
            Err(Error::Policy { state: 0 })
        );
    }
    assert_eq!(
        task.compare_mixtures(&BASE, &NEW, f64::NAN, 0),
        Err(Error::Iteration)
    );
    assert_eq!(
        task.compare_mixtures(&BASE, &NEW[..2], 0.9, 4),
        Err(Error::Shape)
    );
    assert_eq!(
        task.compare_mixtures(&BASE, &[NEW[0], NEW[1], [1., 0.]], 1., 0),
        Err(Error::Policy { state: 2 })
    );
    let bad = [Some(0), None, None];
    assert_eq!(
        task.compare_policies(&[Some(0), Some(0), None], &bad, 1., 0),
        Err(Error::Policy { state: 1 })
    );
    let masked = Mdp::new(0, vec![vec![vec![], vec![branch(1., 0, 0., 1.)]]]).unwrap();
    assert_eq!(
        masked.compare_mixtures(&[[0., 1.]], &[[0.5, 0.5]], 0.9, 1),
        Err(Error::Policy { state: 0 })
    );
    assert_eq!(
        masked.compare_policies(&[Some(0)], &[Some(1)], 0.9, 1),
        Err(Error::Policy { state: 0 })
    );
    let extremes = Mdp::new(
        0,
        vec![vec![
            vec![branch(1., 0, f64::MAX, 0.)],
            vec![branch(1., 0, -f64::MAX, 0.)],
        ]],
    )
    .unwrap();
    assert_eq!(
        extremes.compare_policies(&[Some(0)], &[Some(1)], 1., 1),
        Err(Error::NonFinite)
    );
}

#[test]
fn a_rare_change_can_be_finite_when_the_local_difference_overflows() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![branch(1., 1, 0., 0.25)], vec![]],
            vec![
                vec![branch(1., 1, -f64::MAX, 0.)],
                vec![branch(1., 1, f64::MAX, 0.)],
            ],
        ],
    )
    .unwrap();
    let report = mdp
        .compare_policies(&[Some(0), Some(0)], &[Some(0), Some(1)], 1., 2)
        .unwrap();
    assert_eq!(report.change(), f64::MAX / 2.);
    assert_eq!(report.states[1].contribution, report.change());
    assert_eq!(report.residual(), 0.);
}

#[test]
fn the_mixed_continuation_can_overflow_even_with_two_equal_finite_returns() {
    let big = 0.9 * f64::MAX;
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![branch(1., 1, 0., 1.)], vec![branch(1., 1, big, 1.)]],
            vec![vec![branch(1., 2, big, 1.)], vec![branch(1., 2, 0., 1.)]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let report = mdp
        .compare_policies(&[Some(0), Some(0), None], &[Some(1), Some(1), None], 1., 2)
        .unwrap();
    assert_eq!(report.change(), 0.);
    assert_eq!(report.states[0].contribution, big);
    assert_eq!(report.states[1].contribution, -big);
    assert_eq!(report.residual(), 0.);
    let reordered = PolicyComparison {
        baseline: 0.,
        candidate: big,
        states: [big, big, -big]
            .map(|contribution| StateContribution {
                discounted_visits: 1.,
                contribution,
            })
            .to_vec(),
    };
    assert_eq!(reordered.residual(), 0.);
}

#[test]
fn subtract_before_rounding_the_common_future() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![branch(1., 1, 0., 1.)], vec![branch(1., 1, 1., 1.)]],
            vec![vec![branch(1., 1, 1e16, 0.)], vec![]],
        ],
    )
    .unwrap();
    let report = mdp
        .compare_policies(&[Some(0), Some(0)], &[Some(1), Some(0)], 1., 2)
        .unwrap();
    // Both individual values round to 1e16. The separately computed advantage is one.
    assert_eq!(report.change(), 0.);
    assert_eq!(report.states[0].contribution, 1.);
    assert_eq!(report.residual(), -1.);
}

#[test]
fn keep_a_live_reward_when_the_path_weight_would_underflow() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![branch(1., 1, 0., 1e-200)], vec![]],
            vec![vec![branch(1., 2, 0., 1e-200)], vec![]],
            vec![vec![branch(1., 2, 0., 0.)], vec![branch(1., 2, 1e300, 0.)]],
        ],
    )
    .unwrap();
    let report = mdp
        .compare_policies(&[Some(0); 3], &[Some(0), Some(0), Some(1)], 1., 3)
        .unwrap();
    assert_eq!(report.states[2].discounted_visits, 0.);
    assert!((report.states[2].contribution - 1e-100).abs() < 1e-115);
    assert!(report.residual().abs() < 1e-115);
}

#[test]
fn compress_cycles_only_after_the_remaining_horizon_stops_changing_the_baseline() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![branch(1., 0, 2., 0.5)], vec![branch(1., 1, 0., 1.)]],
            vec![vec![branch(1., 1, 3., 0.5)], vec![branch(1., 2, 0., 1.)]],
            vec![vec![branch(1., 2, 4., 0.5)], vec![branch(1., 0, 0., 1.)]],
        ],
    )
    .unwrap();
    let old = [Some(0); 3];
    let new = [Some(1); 3];
    for steps in [1, 3, 5, 11, 12, 31, 66, 124, 1023, 1024, 1025] {
        let report = mdp.compare_policies(&old, &new, 1., steps).unwrap();
        let mut expected = [StateContribution::default(); 3];
        for t in 0..steps {
            let s = t % 3;
            let c = |h| (0..h).fold(0., |v, _| 1. + 0.5 * v);
            let after = (2 + (s + 1) % 3) as f64 * c(steps - t - 1);
            let before = (2 + s) as f64 * c(steps - t);
            expected[s].discounted_visits += 1.;
            expected[s].contribution += after - before;
        }
        for (actual, expected) in report.states.iter().zip(expected) {
            assert_eq!(actual.discounted_visits, expected.discounted_visits);
            assert!((actual.contribution - expected.contribution).abs() < 1e-11);
        }
        assert!(report.residual().abs() < 1e-11);
    }
    let forever = mdp.compare_policies(&new, &new, 1., usize::MAX).unwrap();
    for state in forever.states {
        assert!((state.discounted_visits / (usize::MAX as f64 / 3.) - 1.).abs() < 1e-14);
        assert_eq!(state.contribution, 0.);
    }
}

#[test]
fn tiny_discounted_weights_cannot_trap_an_already_converged_sweep() {
    let mdp = Mdp::new(
        0,
        vec![vec![
            vec![branch(1., 0, 1., 1.)],
            vec![branch(1., 0, 2., 1.)],
        ]],
    )
    .unwrap();
    let report = mdp
        .compare_policies(&[Some(0)], &[Some(1)], 0.9, usize::MAX)
        .unwrap();
    assert!((report.states[0].discounted_visits - 10.).abs() < 1e-13);
    assert!((report.change() - 10.).abs() < 1e-13);
    assert!(report.residual().abs() < 1e-13);
}

#[test]
fn shared_transitions_carry_the_visitation_mass_once() {
    let policy = [[1., 13., 11., 3.].map(|p| p / 28.)];
    assert_eq!(
        crate::root::decision_mass(policy[0].into_iter()).unwrap(),
        1_f64.next_down()
    );
    let model = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, 0.)]; 4]]).unwrap();
    let report = model.compare_mixtures(&policy, &policy, 1., 4096).unwrap();
    assert_eq!(report.states.first().unwrap().discounted_visits, 4096.);
    assert_eq!(report.change(), 0.);
    // Entry 0 is cached too, but unreachable. Skipping it must not
    // disable the cache for the next state.
    let both = Mdp::new(
        1,
        vec![
            vec![vec![Branch::new(1., 0, 0.)]; 4],
            vec![vec![Branch::new(1., 1, 0.)]; 4],
        ],
    )
    .unwrap();
    let repeated = [policy[0]; 2];
    let report = both
        .compare_mixtures(&repeated, &repeated, 1., 4096)
        .unwrap();
    assert_eq!(report.states.last().unwrap().discounted_visits, 4096.);
    assert_eq!(report.states.first().unwrap().discounted_visits, 0.);
}

#[test]
fn sharing_a_transition_does_not_require_sharing_a_reward() {
    let p = [1., 3., 6., 2.].map(|x| x / 12.);
    let model = Mdp::new(0, vec![vec![p.map(|w| Branch::new(w, 0, 0.)).into()]]).unwrap();
    let fixed = [Some(0)];
    let chance = model.compare_policies(&fixed, &fixed, 1., 4096).unwrap();
    // This mean reward cannot be represented as one binary64 edge.
    let model = Mdp::new(
        0,
        vec![vec![
            vec![Branch::new(1., 0, f64::from_bits(1))],
            vec![Branch::new(1., 0, 0.)],
            vec![Branch::new(1., 0, 0.)],
            vec![Branch::new(1., 0, 0.)],
        ]],
    )
    .unwrap();
    let mixed = model.compare_mixtures(&[p], &[p], 1., 4096).unwrap();
    for report in [chance, mixed] {
        assert_eq!(report.candidate, 0.);
        assert_eq!(report.states.first().unwrap().discounted_visits, 4096.);
    }
}

#[test]
fn a_rare_action_and_a_rare_start_keep_the_same_credit() {
    let d = 2_f64.powi(-36);
    let e = f64::EPSILON;
    let p = [f64::from_bits(1), 0.5, 0.5 + d];
    let live = |r| {
        vec![
            vec![Branch::new(1., 3, 0.)],
            vec![Branch::new(1., 3, r)],
            vec![],
        ]
    };
    let model = Mdp::new(
        0,
        vec![
            [1, 2, 3].map(|s| vec![Branch::new(1., s, 0.)]).into(),
            live(2_f64.powi(1022)),
            live(-2. * e * (1. + d / 2.)),
            vec![vec![]; 3],
        ],
    )
    .unwrap();
    let old = [p, [1., 0., 0.], [1., 0., 0.], [0.; 3]];
    let new = [p, [0., 1., 0.], [0., 1., 0.], [0.; 3]];
    let report = model.compare_mixtures(&old, &new, 1., 2).unwrap();
    let direct = model
        .compare_mixtures_from(&[0., p[0], p[1], p[2]], &old, &new, 1., 1)
        .unwrap();
    let credit = |r: &super::PolicyComparison| r.states.get(1).unwrap().contribution;
    assert_eq!(report.change(), -e * d / 2. / (1. + d));
    assert_eq!(credit(&report), credit(&direct));
    assert_eq!(credit(&report), e / (1. + d));
    assert!(credit(&report) + report.states.get(2).unwrap().contribution < 0.);
}
