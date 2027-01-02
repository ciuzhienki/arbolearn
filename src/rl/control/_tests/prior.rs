use super::*;

#[test]
fn prior_draw_and_retrace_use_the_same_execution_probability() {
    use crate::rl::{ActionEvaluator, ActionQuery, Policy, returns::Lambda};
    use crate::root::{PriorUpdate, Selection};

    let q = QTable::default();
    let obs = Discrete::new((), ['x', 'y', 'z']);
    let rule = ActionPrior::new(
        PriorUpdate::new(1.),
        |_: &Discrete<(), char>, &a: &char| {
            if a == 'z' { 7. } else { 1. }
        },
    );
    let targets = q.targets_with(&obs, rule).unwrap();
    let mut table = q.policy(rule);
    let mut actor = ValuePolicy::new(&q, rule);
    let one = Lambda::new(1.).unwrap();
    for seed in 0..16 {
        let mut rng = Rng::new(seed);
        let mut other = rng.clone();
        let d = table.act(&obs, &mut rng).unwrap();
        let chosen = actor.act(&obs, &mut other).unwrap();
        assert_eq!((d.action, rng), (chosen.action, other));
        let p = targets
            .probability_of(Selection::Sample, |&a| a == d.action)
            .unwrap();
        assert_eq!(d.info.probability, p);
        let query = ActionQuery {
            observation: &obs,
            action: Some(&d.action),
            seed,
        };
        let e = table.evaluate_actions(&[query]).unwrap()[0];
        assert_eq!(e, actor.evaluate_actions(&[query]).unwrap()[0]);
        assert_eq!(e.probability, p);
        assert_eq!(e.retrace(p).coefficient(one), Ok(1.));
    }
}

#[test]
fn same_prior_at_collection_reanalysis_and_double_expected_update() {
    use crate::rl::{ActionEvaluator, ActionQuery, Policy, training::Learner};
    use crate::root::{PriorUpdate, PriorValue};
    let mut q = QTable::default();
    q.set(2, 3, 1.).unwrap();
    let other = QTable::new(4.).unwrap();
    let row = sample();
    let obs = &row.next.observation;
    let rule = ActionPrior::new(
        PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft),
        |o: &Discrete<u8, u8>, a: &u8| {
            if o.state != 2 {
                0.
            } else if *a == 2 {
                3.
            } else {
                1.
            }
        },
    );
    let v = q.expected_value(obs, rule).unwrap();
    let mut actor = ValuePolicy::new(&q, rule);
    assert_eq!(
        q.targets_with(obs, rule).unwrap(),
        actor.targets(&[obs]).unwrap()[0]
    );
    let query = ActionQuery {
        seed: 7,
        observation: obs,
        action: Some(&3),
    };
    let mut tab = q.policy(rule);
    assert_eq!(
        tab.evaluate_actions(&[query]).unwrap(),
        actor.evaluate_actions(&[query]).unwrap()
    );
    for seed in 0..32 {
        let d = tab.act(obs, &mut Rng::new(seed)).unwrap();
        assert_eq!(
            d.action,
            actor.act(obs, &mut Rng::new(seed)).unwrap().action
        );
        assert!((d.info.probability - 0.5).abs() < 1e-14);
    }
    let double = actor.with_critic(&other).targets(&[obs]).unwrap()[0]
        .value
        .unwrap();
    let mut direct = q.clone();
    let change = direct.expected_sarsa(&row, 1., 0.8, rule).unwrap();
    assert_eq!(change.target, row.next.backup(0.8).apply(v));
    let mut bad = sample();
    bad.next.observation.state = 3;
    let original = q.clone();
    let mut learner = q.learner(0.5, 0.8, rule).unwrap().with_critic(&other);
    assert!(learner.update(&[&row, &bad]).is_err());
    assert_eq!(q, original);
    let updates = q
        .learner(0.5, 0.8, rule)
        .unwrap()
        .with_critic(&other)
        .update(&[&row, &row])
        .unwrap();
    assert_eq!(updates[0].target, row.next.backup(0.8).apply(double));
    assert_eq!(updates[1].before, updates[0].after);
    bad.next.discount = 0.;
    assert_eq!(
        q.expected_sarsa(&bad, 1., 1., rule).unwrap().target,
        bad.next.reward
    );
}

#[test]
fn wide_table_projects_each_legal_weight_once_in_slot_order() {
    use crate::root::PriorUpdate;
    use std::cell::Cell;
    let mut q = QTable::default();
    for i in 0..129 {
        q.set(0, i, f64::from(i % 7)).unwrap();
    }
    for n in [63, 64, 65, 129] {
        let obs = Discrete::new(0, (0..n).rev().collect::<Vec<_>>());
        let next = Cell::new(n);
        let rule = ActionPrior::new(PriorUpdate::new(0.4), |_: &Discrete<i32, i32>, a: &i32| {
            assert_eq!(next.replace(*a), *a + 1);
            f64::from(*a % 5)
        });
        let targets = q.targets_with(&obs, rule).unwrap();
        assert_eq!(next.get(), 0);
        let weights: Vec<_> = obs.actions.iter().map(|a| f64::from(*a % 5)).collect();
        let mut expected = vec![0.; n as usize];
        let value = PriorUpdate::new(0.4)
            .write_targets(&q.values(&obs), &weights, &mut expected)
            .unwrap();
        assert_eq!(targets.value, Some(value));
        assert!(
            targets
                .policy
                .into_iter()
                .eq(obs.actions.into_iter().zip(expected))
        );
    }
}
