use super::*;
use crate::model::{self, ModelSearch};
use crate::rl::{
    Step, Transition as Row,
    mdp::{Branch, Mdp},
    planning::{Deterministic, FiniteModel, OneStep},
    returns::{gae, lambda_returns},
};
use crate::search::{Config, Noise, Spec};

mod plan;
mod rivals;

#[test]
fn each_prefix_gives_the_same_target_in_search_replay_and_gae() {
    let value = |s: usize| 2. * s as f64 + 1.;
    let obs = |s| Discrete::new(s, [0usize]);
    let mut rows = Vec::new();
    for (i, r) in [1.25, -2.5, 5.].into_iter().enumerate() {
        let mut next = if i == 2 {
            Step::terminal(Discrete::new(i + 1, []), r)
        } else {
            Step::new(obs(i + 1), r)
        };
        next.discount = [0.75, 0.25, 0.][i];
        rows.push(Row {
            observation: obs(i),
            action: 0,
            info: value(i),
            next,
        });
    }
    // Treat each f64 input as an exact binary rational after computing the two effective discounts a and b. Round T and T-1 independently. For this path T = 5/4 + a * (3 + lambda * (-11/2 + 5*b)). A single step uses lambda zero. The final reward equals the previous bootstrap.
    let cases = [
        (0., [(1.25, 0.25); 4]),
        (
            0.9,
            [
                (3.2750000000000004, 2.2750000000000004),
                (2.53671875, 1.5367187500000001),
                (0.9124999999999999, -0.08750000000000013),
                (0.32187499999999997, -0.6781250000000001),
            ],
        ),
        (
            1.,
            [
                (3.5, 2.5),
                (2.703125, 1.703125),
                (0.9499999999999998, -0.05000000000000014),
                (0.3125, -0.6875),
            ],
        ),
    ];
    for (k, lambda) in [0., 0.25, 0.8, 1.].into_iter().enumerate() {
        for (gamma, reference) in cases {
            let step = |&s: &usize, _| Ok::<_, ()>(rows[s].next.clone());
            let model = Deterministic::new(gamma, step, |o| value(o.state)).unwrap();
            let mut planner = LambdaModel::new(model, lambda).unwrap();
            let mut roots = Vec::new();
            planner.initial(&[&obs(0)], &mut roots);
            let mut total = 0.;
            for n in 1..=6 {
                let sample = &rows[..n.min(rows.len())];
                let target = lambda_returns(sample, gamma, lambda, |o| value(o.state)).unwrap()[0];
                let advantage =
                    gae(sample, gamma, lambda, |x| *x, |_, o| value(o.state)).unwrap()[0];
                assert_eq!(advantage.target, target);
                assert_eq!(
                    (target, advantage.advantage),
                    reference[if n == 1 { 0 } else { k }],
                    "gamma={gamma} lambda={lambda} visits={n}"
                );
                total += target;
                let config = Config {
                    search_single_action: true,
                    ..Default::default()
                };
                let mut tree = ModelSearch::new(&roots[0], config).unwrap();
                let mut spec = Spec::halving(n as u32);
                spec.noise = Noise::Zero;
                tree.begin(spec).unwrap();
                model::single(&mut tree, &mut planner, 1, || false).unwrap();
                let edge = tree.outcome().root_node().edge(0).unwrap();
                assert_eq!(edge.visits as usize, n);
                let q = edge.value().unwrap();
                // Replaying the retained tree uses the deepest available prefix.
                // A second decay multiplies the weight on each continuation.
                for readout in [0., 0.3, 0.7, 1.] {
                    let rule = crate::root::TreeRule::default().with_trace_decay(readout);
                    let expected =
                        lambda_returns(sample, gamma, lambda * readout, |o| value(o.state))
                            .unwrap()[0];
                    let actual = tree.outcome().revalue(rule).unwrap()[0].value;
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "{gamma} {lambda} {readout} {n}: {actual} {expected}"
                    );
                }
                assert!(
                    (q - total / n as f64).abs() < 1e-12,
                    "{gamma} {lambda} {n}: {q} {total}"
                );
            }
        }
    }
}

#[test]
fn a_first_visit_matches_the_same_value_at_a_time_limit() {
    let m = 2f64.powi(54);
    let start = Discrete::new(0usize, [0usize]);
    for end in [crate::rl::End::Continuing, crate::rl::End::Truncated] {
        for lambda in [0., 2f64.powi(-54), 0.3, 1.] {
            let step = |_: &usize, _| {
                let mut next = Step::new(Discrete::new(1usize, [0usize]), -m);
                next.end = end;
                Ok::<_, ()>(next)
            };
            let base = Deterministic::new(1., step, |_| m).unwrap();
            let mut model = LambdaModel::new(base, lambda).unwrap();
            let q = OneStep::new(&mut model).values(&[&start]).unwrap();
            assert_eq!(q[0].values, [(0, 0.)], "{end:?} {lambda}");
        }
    }
}

#[test]
fn chance_outcomes_consume_one_factor_and_terminal_payoffs_are_final() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(0.25, 1, 1.), Branch::new(0.75, 2, 3.)]],
            vec![vec![Branch::new(1., 2, 7.)]],
            vec![vec![]],
        ],
    )
    .unwrap();
    let base = FiniteModel::new(&mdp, 0.5, Some(&[0., 4., 99.])).unwrap();
    let mut model = LambdaModel::new(base, 0.25).unwrap();
    let obs = Discrete::new(0usize, [0usize]);
    let q = OneStep::new(&mut model).values(&[&obs]).unwrap();
    assert_eq!(q[0].values, [(0, 3.)]);
    let mut edges = Vec::new();
    model.evaluate(
        &[&Input {
            parent: 0,
            action: 0,
        }],
        &mut edges,
    );
    let step = edges.pop().unwrap();
    assert_eq!((step.reward, step.discount), (0., 1.));
    let parent = *step.child.handle().unwrap();
    model.evaluate(
        &[&Input { parent, action: 0 }, &Input { parent, action: 1 }],
        &mut edges,
    );
    assert_eq!((edges[0].reward, edges[0].discount), (2.5, 0.125));
    assert_eq!(edges[0].backup().apply(7.), 3.375);
    assert_eq!(edges[1].child, Prediction::Terminal(0.));
    assert_eq!((edges[1].reward, edges[1].discount), (3., 0.5));
    let invalid = Discrete::new(99usize, [0usize]);
    assert_eq!(
        OneStep::new(&mut model).values(&[&invalid]),
        Err(PlanError::Model)
    );
}

#[test]
fn reject_invalid_weights_and_preserve_invalid_discounts() {
    for lambda in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            LambdaModel::new((), lambda),
            Err(returns::Error::InvalidLambda)
        ));
    }
    let bad = Deterministic::new(
        1.,
        |_: &usize, _| {
            let mut s = Step::new(Discrete::new(0usize, [0usize]), 1.);
            s.discount = 1.5;
            Ok::<_, ()>(s)
        },
        |_| 2.,
    )
    .unwrap();
    let mut model = LambdaModel::new(bad, 0.1).unwrap();
    let obs = Discrete::new(0usize, [0usize]);
    assert_eq!(
        OneStep::new(&mut model).values(&[&obs]),
        Err(PlanError::Search(crate::search::Error::InvalidDiscount))
    );
}
