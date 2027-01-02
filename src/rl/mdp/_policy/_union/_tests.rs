use super::*;
use crate::rl::{Env, mdp::Branch};
use crate::rng::Rng;
use crate::root::Rule;

const A: [Option<usize>; 3] = [Some(0), Some(0), None];
const B: [Option<usize>; 3] = [Some(2), Some(2), None];

fn task() -> Mdp {
    Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 2, 1.)],
                vec![Branch::new(1., 2, 20.)],
                vec![Branch::new(1., 1, 0.)],
            ],
            vec![
                vec![Branch::new(0.25, 0, 1.), Branch::new(0.75, 2, 4.)],
                vec![],
                vec![Branch::new(1., 2, -3.)],
            ],
            vec![vec![], vec![], vec![]],
        ],
    )
    .unwrap()
}

#[test]
fn share_only_the_proposed_moves_with_a_fresh_cursor() {
    let mut mdp = task();
    let mut rng = Rng::new(0);
    mdp.reset(&mut rng).unwrap();
    let mut kept = mdp.policy_union(&[B, A, B]).unwrap();
    assert_eq!(kept.legal(0).unwrap(), [0, 2]);
    assert_eq!(kept.legal(1).unwrap(), [0, 2]);
    assert_eq!(kept.legal(2).unwrap(), []);
    assert_eq!(kept.actions(), 3);
    assert!(kept.outcomes(0, 1).is_none());
    assert!(kept.outcomes(1, 1).is_none());
    assert!(std::ptr::eq(
        kept.outcomes(1, 0).unwrap(),
        mdp.outcomes(1, 0).unwrap()
    ));
    assert_eq!(kept.step(&0, &mut rng).unwrap_err(), Error::NeedsReset);
    assert_eq!(kept.reset(&mut rng).unwrap().actions, [0, 2]);
    assert_eq!(kept.step(&1, &mut rng).unwrap_err(), Error::Action);
    assert_eq!(kept.step(&2, &mut rng).unwrap().observation.state, 1);
    assert_eq!(mdp.step(&1, &mut rng).unwrap().reward, 20.);
    let one = kept.policy_union(&[A]).unwrap();
    assert_eq!(one.legal(0).unwrap(), [0]);
    assert_eq!(
        one.evaluate_policy(&B, 1., 2),
        Err(Error::Policy { state: 0 })
    );
    assert_eq!(
        one.policy_union(&[B]).unwrap_err(),
        Error::Policy { state: 0 }
    );
    assert_eq!(
        one.evaluate_mixture(&[[0., 0., 1.], [1., 0., 0.], [0.; 3]], 1., 2),
        Err(Error::Policy { state: 0 })
    );
}

#[test]
fn greedy_countdown_dominates_each_complete_proposal_from_every_state() {
    let mdp = task();
    let kept = mdp.policy_union(&[A, B]).unwrap();
    for gamma in [0., 0.7, 1.] {
        let layers = kept.countdown(gamma, 9, Rule::GREEDY, None).unwrap();
        for (h, layer) in layers.iter().enumerate() {
            let solved = kept.value_iteration(gamma, 0., h + 1).unwrap();
            for policy in [A, B] {
                let original = mdp.evaluate_policy(&policy, gamma, h + 1).unwrap();
                assert_eq!(
                    kept.evaluate_policy(&policy, gamma, h + 1).unwrap(),
                    original
                );
                for (state, &v) in original.iter().enumerate().take(2) {
                    let value = layer
                        .source
                        .at(state)
                        .unwrap()
                        .values
                        .into_iter()
                        .map(|(_, q)| q)
                        .fold(f64::NEG_INFINITY, f64::max);
                    assert!(value >= v);
                    assert_eq!(solved.values[state], value);
                }
            }
        }
    }
    // Strictly better than either proposal by switching at the successor.
    assert_eq!(kept.value_iteration(1., 0., 2).unwrap().values[0], 3.25);
    assert_eq!(mdp.evaluate_policy(&A, 1., 2).unwrap()[0], 1.);
    assert_eq!(mdp.evaluate_policy(&B, 1., 2).unwrap()[0], -3.);
}

#[test]
fn all_masks_and_inactive_rows_are_checked_before_planning() {
    let mdp = task();
    assert_eq!(
        mdp.policy_union(&[] as &[&[Option<usize>]]).unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        mdp.policy_union(&[&A[..], &B[..2]]).unwrap_err(),
        Error::Shape
    );
    for (state, bad) in [(0, None), (0, Some(3)), (1, Some(1)), (2, Some(0))] {
        let mut invalid = A;
        invalid[state] = bad;
        assert_eq!(
            mdp.policy_union(&[A, invalid]).unwrap_err(),
            Error::Policy { state }
        );
    }
}
