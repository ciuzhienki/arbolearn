//! Verify the exhaustive scheduler against finite returns and a branching decision.

use super::*;
use crate::rl::returns::{ReturnFit, ReturnPlan};
use std::num::NonZeroUsize;

fn mixture() -> ReturnPlan {
    ReturnPlan::fit_for_test(&[(1, 0.25), (2, 0.25), (4, 0.5)])
}

#[test]
fn one_policy_matches_mixed_horizons_even_at_a_cut() {
    let model = cycle()
        .policy_model(&[[0.75, 0., 0.25], [0., 0.5, 0.5], [0.; 3]])
        .unwrap();
    let pi = [Some(0), Some(0), None];
    let plan = mixture();
    for steps in [1, 2, 3, 4, 8] {
        for gamma in [0., 0.7, 1.] {
            let result = model
                .lookahead_with_plan(gamma, steps, Rule::GREEDY, None, &plan)
                .unwrap();
            for state in [0, 1] {
                let exact: f64 = plan
                    .weights()
                    .map(|(n, w)| {
                        w * model.evaluate_policy(&pi, gamma, n.min(steps)).unwrap()[state]
                    })
                    .sum();
                let root = result.source.at(state).unwrap();
                assert!((root.values[0].1 - exact).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn continuation_cannot_condition_on_the_future_horizon() {
    let row = |s, r| vec![Branch::new(1., s, r)];
    let model = Mdp::new(
        0,
        vec![
            vec![row(1, 0.), vec![]],
            vec![row(3, 3.), row(2, 0.)],
            vec![row(3, 4.), vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let plan = mixture();
    let leaf = [0., 0., 0., f64::NAN];
    let result = model
        .lookahead_with_plan(1., 4, Rule::GREEDY, Some(&leaf), &plan)
        .unwrap();
    // On reaching state 1 choose between 3 now and (2/3) * 4 later.
    // A quarter of paths stop before reaching this second decision.
    assert!((result.source.at(0).unwrap().values[0].1 - 2.25).abs() < 1e-12);
    let clairvoyant: f64 = plan
        .weights()
        .map(|(n, w)| {
            let fixed = model.lookahead(1., n, Rule::GREEDY, Some(&leaf)).unwrap();
            w * fixed.source.at(0).unwrap().values[0].1
        })
        .sum();
    assert!((clairvoyant - 2.75).abs() < 1e-12);
}

#[test]
fn coincident_sweeps_do_not_skip_an_earlier_bootstrap() {
    let end = |r| vec![vec![Branch::new(1., 1, r)]];
    let model = Mdp::new(0, vec![end(0.), end(2.)]).unwrap();
    let plan = ReturnPlan::fit_for_test(&[(1, 0.25), (2, 0.25), (4, 0.), (8, 0.5)]);
    // gamma zero would mask the continuation, so make state 1 absorbing
    // with a zero task discount after its fixed immediate payment.
    let mut payment = Branch::new(1., 1, 2.);
    payment.discount = 0.;
    let task = Mdp::new(0, vec![end(0.), vec![vec![payment]]]).unwrap();
    let value = task
        .lookahead_with_plan(1., 8, Rule::GREEDY, Some(&[1., 6.]), &plan)
        .unwrap();
    assert!((value.source.at(0).unwrap().values[0].1 - 3.).abs() < 1e-12);
    let cold = ReturnFit::<f64>::new(NonZeroUsize::new(8).unwrap()).freeze();
    let fresh = model
        .lookahead_with_plan(1., usize::MAX, Rule::GREEDY, Some(&[1., 6.]), &cold)
        .unwrap();
    assert_eq!(fresh.source.at(0).unwrap().values, [(0, 6.)]);
    assert!(matches!(
        model.lookahead_with_plan(1., 0, Rule::GREEDY, None, &plan),
        Err(Error::Iteration)
    ));
    assert!(matches!(
        model.lookahead_with_plan(1., 8, Rule::GREEDY, Some(&[0., f64::NAN]), &plan),
        Err(Error::NonFinite)
    ));
}
