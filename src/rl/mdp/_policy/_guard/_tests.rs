use super::*;
use crate::rl::{Discrete, Policy, mdp::Branch};
use crate::rng::Rng;

fn entry(policy: &mut FrozenPolicy<'_>, state: usize) -> (usize, f64) {
    let out = policy
        .act(&Discrete::new(state, [1, 0]), &mut Rng::new(7))
        .unwrap();
    (out.action, out.info.value)
}

#[test]
fn guards_compare_baseline_tails_but_report_deployed_returns() {
    let end = |r| Branch::new(1., 2, r);
    let task = Mdp::new(
        0,
        vec![
            vec![vec![end(5.)], vec![Branch::new(1., 1, 0.)]],
            vec![vec![end(4.)], vec![end(9.)]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let b = [[1., 0.], [1., 0.], [0., 0.]];
    let q = [[0., 1.], [0., 1.], [0., 0.]];
    let mut layers = task.guarded_countdown(&b, &q, 1., 2).unwrap();
    // A guard computed from candidate continuations would see 9 here.
    assert_eq!(entry(&mut layers[1], 0), (0, 5.));
    assert_eq!(entry(&mut layers[0], 1), (1, 9.));
    // A cycle where the best action is different on the last step.
    let task = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 3.)], vec![Branch::new(1., 0, 1.)]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let mut layers = task
        .guarded_countdown(&[b[0], b[2]], &[q[0], q[2]], 1., 4)
        .unwrap();
    for (i, layer) in layers.iter_mut().enumerate() {
        assert_eq!(entry(layer, 0), (usize::from(i > 0), 3. + i as f64));
    }
}

#[test]
fn stochastic_cycles_improve_at_all_horizons_with_partial_transfers() {
    let mut coin = Branch::new(0.5, 0, 1.);
    coin.discount = 0.75;
    let task = Mdp::new(
        0,
        vec![
            vec![
                vec![coin, Branch::new(0.5, 1, 0.5)],
                vec![Branch::new(1., 2, 1.)],
                vec![Branch::new(1., 2, -1.)],
            ],
            vec![
                vec![Branch::new(1., 0, 1.)],
                vec![Branch::new(1., 1, 2.)],
                vec![],
            ],
            vec![vec![], vec![], vec![]],
        ],
    )
    .unwrap();
    let b = [[1., 0., 0.], [1., 0., 0.], [0.; 3]];
    let q = [[0., 0.5, 0.5], [0., 1., 0.], [0.; 3]];
    for gamma in [0., 0.25, 0.9, 1.] {
        let mut remaining = vec![0.; 3];
        let mut plan = task.guarded_countdown(&b, &q, gamma, 20).unwrap();
        for (i, layer) in plan.iter_mut().enumerate() {
            let base = task.evaluate_mixture(&b, gamma, i + 1).unwrap();
            let mut current = vec![0.; 3];
            for s in 0..2 {
                let obs = Discrete::new(s, task.legal(s).unwrap());
                let decision = layer.act(&obs, &mut Rng::new(13)).unwrap();
                let mut exact = 0.;
                for &a in task.legal(s).unwrap() {
                    use crate::rl::control::ActionProbability;
                    let p = layer.action_probability(&obs, &decision, &a).unwrap();
                    if i == 0 && s == 0 {
                        assert!((p - [3. / 7., 0.5, 1. / 14.][a]).abs() < 1e-12);
                    }
                    exact += p * task.action_value(s, a, gamma, &remaining).unwrap();
                }
                current[s] = decision.info.value;
                assert!((current[s] - exact).abs() < 1e-12);
                assert!(current[s] >= base[s] - 1e-12);
            }
            remaining = current;
        }
    }
}

#[test]
fn validation_includes_candidate_masks_and_unused_terminals() {
    let end = Branch::new(1., 1, 1.);
    let task = Mdp::new(0, vec![vec![vec![end], vec![]], vec![vec![], vec![]]]).unwrap();
    let good = [[1., 0.], [0., 0.]];
    for (bad, s) in [([[0., 1.], [0., 0.]], 0), ([[1., 0.], [1., 0.]], 1)] {
        assert_eq!(
            task.guarded_countdown(&bad, &good, 1., 1).unwrap_err(),
            Error::Policy { state: s }
        );
        assert_eq!(
            task.guarded_countdown(&good, &bad, 1., 1).unwrap_err(),
            Error::Policy { state: s }
        );
    }
    assert_eq!(
        task.guarded_countdown(&good, &good[..1], 1., 1)
            .unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        task.guarded_countdown(&good, &good, 1., 0).unwrap_err(),
        Error::Iteration
    );
    assert_eq!(
        task.guarded_countdown(&good, &good, f64::NAN, 1)
            .unwrap_err(),
        Error::Iteration
    );
    assert_eq!(
        task.guarded_countdown(&good, &good, 1., usize::MAX)
            .unwrap_err(),
        Error::Shape
    );
}
