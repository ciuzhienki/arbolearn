use super::*;
use crate::rl::{
    ActionEvaluator, ActionQuery, Step,
    mdp::{Branch, Mdp},
    planning::{Deterministic, FiniteModel, LambdaModel, OneStep, Planner},
};
use crate::search::Noise;
use crate::utility::{Backup, GeneralSum};

#[test]
fn shaped_edges_telescope_in_fixed_player_coordinates() {
    let a = Backup {
        reward: GeneralSum([1., 3.]),
        discount: 0.25,
    };
    let b = Backup {
        reward: GeneralSum([2., -2.]),
        discount: 0.5,
    };
    let p = GeneralSum([5., 2.]);
    let q = GeneralSum([0., -4.]);
    let r = GeneralSum([8., 7.]);
    assert_eq!(a.shaped(p, q).then(b.shaped(q, r)), a.then(b).shaped(p, r));
    let closed = Backup {
        reward: 3.,
        discount: 0.,
    };
    assert_eq!(closed.shaped(2., f64::NAN).reward, 1.);
}

#[test]
fn shaping_and_lambda_preserve_the_same_centered_return_at_every_depth() {
    let model = || {
        Deterministic::new(
            0.5,
            |&s: &i32, a| {
                Ok::<_, ()>(if s == 3 {
                    Step::terminal(Discrete::new(4, []), 8.)
                } else {
                    Step::new(Discrete::new(s + 1, [0, 1]), 2. * f64::from(a))
                })
            },
            |obs| f64::from(obs.state) + 4.,
        )
        .unwrap()
    };
    let potential = |&s: &i32| 1.5 - f64::from(s) * 0.5;
    let obs = Discrete::new(0, [0, 1]);
    let query = [ActionQuery {
        seed: 3,
        observation: &obs,
        action: Some(&0),
    }];
    for lambda in [0., 0.5, 1.] {
        for visits in [2, 4, 8, 32] {
            let mut original = Planner::new(LambdaModel::new(model(), lambda).unwrap(), visits);
            let mut first = Planner::new(
                LambdaModel::new(PotentialModel::new(model(), potential), lambda).unwrap(),
                visits,
            );
            let mut last = Planner::new(
                PotentialModel::new(LambdaModel::new(model(), lambda).unwrap(), potential),
                visits,
            );
            original.spec.noise = Noise::Zero;
            first.spec.noise = Noise::Zero;
            last.spec.noise = Noise::Zero;
            let base = original.recurrent().evaluate_actions(&query).unwrap()[0];
            let a = first.recurrent().evaluate_actions(&query).unwrap()[0];
            let b = last.recurrent().evaluate_actions(&query).unwrap()[0];
            assert_eq!(a, b);
            assert!((a.value - base.value + potential(&0)).abs() < 1e-12);
            assert!((a.q - base.q + potential(&0)).abs() < 1e-12);
            assert!((a.probability - base.probability).abs() < 1e-12);
        }
    }
}

#[test]
fn chance_afterstates_and_terminal_payoffs_cancel_their_potentials() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(0.25, 1, 1.), Branch::new(0.75, 2, 3.)]],
            vec![vec![Branch::new(1., 2, 7.)]],
            vec![vec![]],
        ],
    )
    .unwrap();
    let inner = FiniteModel::new(&mdp, 0.5, Some(&[0., 4., 99.])).unwrap();
    let mut model = PotentialModel::new(inner, |&s: &usize| 2. + s as f64);
    let obs = Discrete::new(0, [0]);
    let q = OneStep::new(&mut model).values(&[&obs]).unwrap();
    assert_eq!(q[0].values, [(0, 1.)]);
    let mut edges = Vec::new();
    model.evaluate(
        &[&Input {
            parent: 0,
            action: 0,
        }],
        &mut edges,
    );
    let first = edges.pop().unwrap();
    let parent = *first.child.handle().unwrap();
    model.evaluate(
        &[&Input { parent, action: 0 }, &Input { parent, action: 1 }],
        &mut edges,
    );
    assert_eq!(first.backup().apply(edges[0].action_value()), 1.);
    assert_eq!(first.backup().apply(edges[1].action_value()), 1.);
    assert_eq!(edges[1].child, Prediction::Terminal(0.));
    let invalid = Discrete::new(99, [0]);
    assert_eq!(
        OneStep::new(&mut model).values(&[&invalid]),
        Err(PlanError::Model)
    );
}
