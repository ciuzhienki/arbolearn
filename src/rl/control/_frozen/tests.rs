//! Validate dense recorded policies and sparse support.
use super::*;
use crate::rl::{
    Step, Transition, reanalyze,
    returns::{TraceConfig, bootstrap_returns, reanalyze_vtrace},
};
use crate::root::TrainingTargets;
use crate::utility::GeneralSum;

#[test]
fn all_occurrences_of_a_physical_action_share_its_recorded_probability() {
    let labels = [
        TrainingTargets {
            policy: vec![(2, 0.125), (0, 0.5), (2, 0.375), (1, 0.)],
            value: Some(7.),
        },
        TrainingTargets {
            policy: vec![(1, 1.)],
            value: Some(-2.),
        },
    ];
    let mut sparse = FrozenPolicy::from_targets(3, &labels).unwrap();
    let mut dense = FrozenPolicy::from_columns(3, &[0.5, 0., 0.5, 0., 1., 0.], [7., -2.]).unwrap();
    let first = Observation::new(0, [2, 0]);
    let next = Observation::new(1, [0, 1]);
    let roots = [(321, &first), (123, &next), (22, &first)];
    let drawn = reanalyze(&mut sparse, roots).unwrap();
    assert_eq!(drawn, reanalyze(&mut dense, roots).unwrap());
    for ((seed, obs), decision) in roots.into_iter().zip(&drawn) {
        assert_eq!(&sparse.act(obs, &mut Rng::new(seed)).unwrap(), decision);
        let query = ActionQuery {
            seed: seed + 1,
            observation: obs,
            action: Some(&decision.action),
        };
        let held = sparse.evaluate_policy(&[query]).unwrap();
        assert_eq!(held, [decision.info]);
        assert_eq!(held[0].probability, if obs.state == 0 { 0.5 } else { 1. });
    }
    let missing = ActionQuery {
        seed: 1,
        observation: &first,
        action: Some(&1),
    };
    assert_eq!(
        sparse.evaluate_policy(&[missing]),
        Err(Error::IllegalAction)
    );
    let low = Observation::new(0, [2]);
    let mut rng = Rng::new(1);
    let saved = rng.clone();
    for obs in [
        &low,
        &Observation::new(0, [0, 3]),
        &Observation::new(1, [1, 1]),
        &Observation::new(4, [1]),
    ] {
        assert!(sparse.act(obs, &mut rng).is_err());
        assert_eq!(rng, saved);
        assert!(reanalyze(&mut dense, [(7, &first), (9, obs)]).is_err());
    }
}

#[test]
fn column_sets_preserve_support_and_reject_duplicates_before_illegal_actions() {
    let mut pi = vec![0.; 4096];
    pi[0] = 0.25;
    pi[4095] = 0.75;
    let mut policy = FrozenPolicy::from_columns(pi.len(), &pi, [1.]).unwrap();
    let mut rng = Rng::new(123);
    let sorted = Observation::new(0, [0, 4095]);
    let mut reference = rng.clone();
    let expected = policy.act(&sorted, &mut reference).unwrap();
    let dense = (0..pi.len()).rev().collect::<Vec<_>>();
    for ids in [vec![4095, 0], dense.clone()] {
        let mut stream = rng.clone();
        let decision = policy.act(&Observation::new(0, ids), &mut stream);
        assert_eq!(decision, Ok(expected));
        assert_eq!(stream, reference);
    }
    let saved = rng.clone();
    let mut repeated = dense.clone();
    repeated.push(1025);
    let mut invalid = dense;
    invalid.extend([usize::MAX, usize::MAX]);
    for (ids, error) in [
        (vec![], Error::NoActions),
        (vec![0], Error::IllegalAction),
        (vec![0, 4095, 4096], Error::IllegalAction),
        (vec![4095, 0, 4095], Error::DuplicateAction),
        (vec![usize::MAX, 0, usize::MAX], Error::DuplicateAction),
        (repeated, Error::DuplicateAction),
        (invalid, Error::DuplicateAction),
    ] {
        assert_eq!(policy.act(&Observation::new(0, ids), &mut rng), Err(error));
        assert_eq!(rng, saved);
    }
}

#[test]
fn frozen_modes_pool_proposals_and_keep_the_state_baseline() {
    let label = TrainingTargets {
        policy: vec![(2, 0.3), (1, 0.4), (2, 0.3)],
        value: Some(-7.),
    };
    let obs = Observation::new(0, [2, 1, 0]);
    let dense = FrozenPolicy::from_targets(3, &[label]).unwrap();
    let mut mode = dense.clone().with_selection(Selection::Mode);
    let mut rng = Rng::new(17);
    let saved = rng.clone();
    let d = mode.act(&obs, &mut rng).unwrap();
    assert_eq!((d.action, d.info.probability, d.info.value), (2, 1., -7.));
    assert_eq!(rng, saved);
    let q = |a| ActionQuery {
        seed: 0,
        observation: &obs,
        action: a,
    };
    let estimates = mode
        .evaluate_policy(&[q(Some(&1)), q(Some(&2)), q(None)])
        .unwrap();
    assert_eq!(
        estimates.iter().map(|e| e.probability).collect::<Vec<_>>(),
        [0., 1., 0.]
    );
    assert_eq!(
        reanalyze(&mut mode, [(12, &obs), (91, &obs)]).unwrap(),
        [d, d]
    );
    assert!(mode.act(&Observation::new(0, [2]), &mut rng).is_err());
    assert_eq!(rng, saved);
    let mut tied = FrozenPolicy::from_columns(3, &[0., 0.5, 0.5], [0.])
        .unwrap()
        .with_selection(Selection::Mode);
    assert_eq!(tied.act(&obs, &mut rng).unwrap().action, 1);
    assert_eq!(rng, saved);

    let mut sample = mode.with_selection(Selection::Sample);
    let mut saved = saved;
    for _ in 0..64 {
        let draw = sample.act(&obs, &mut rng).unwrap();
        assert_eq!(
            Selection::Sample.draw([0., 0.4, 0.6].into_iter(), &mut saved),
            Some((draw.action, draw.info.probability))
        );
        assert_eq!(
            draw.info,
            sample
                .evaluate_policy(&[ActionQuery {
                    seed: 0,
                    observation: &obs,
                    action: Some(&draw.action)
                }])
                .unwrap()[0]
        );
    }
    assert_eq!(rng, saved);
}

#[test]
fn a_legal_action_without_mass_has_a_state_target_but_no_fictitious_q() {
    let mut frozen = FrozenPolicy::from_columns(
        2,
        &[0., 1., 1., 0.],
        [GeneralSum([3., 2.]), GeneralSum([4., -1.])],
    )
    .unwrap();
    let row = Transition {
        observation: Observation::new(0, [0, 1]),
        action: 0,
        info: 0.5,
        next: Step::new(Observation::new(1, [0]), GeneralSum([100., -200.])),
    };
    let batch = std::slice::from_ref(&row);
    let trace = reanalyze_vtrace(batch, &mut frozen, TraceConfig::default(), |&x| x).unwrap();
    assert_eq!(trace[0].target, GeneralSum([3., 2.]));
    assert_eq!(trace[0].advantage, GeneralSum([0., 0.]));
    assert_eq!(
        bootstrap_returns([&row.next], &mut frozen, 0.5, 0, None).unwrap(),
        [GeneralSum([102., -200.5])]
    );
}

#[test]
fn recorded_masks_keep_behavior_probabilities_and_sampling_intact() {
    use crate::rl::control::ActionProbability;

    let base = FrozenPolicy::from_states(4, [None, Some(([0.25, 0., 0.75, 0.], 5.))]).unwrap();
    let obs = Observation::new(1, [3, 2, 1, 0]);
    let query = |action| ActionQuery {
        observation: &obs,
        seed: 0,
        action,
    };
    let masked = base
        .clone()
        .with_eligibility(vec![false, false, false, false, true, false, true, true])
        .unwrap();
    for selection in [Selection::Sample, Selection::Mode] {
        let mut policy = masked.clone().with_selection(selection);
        let mut reference = base.clone().with_selection(selection);
        let mut rng = Rng::new(19);
        let mut original = rng.clone();
        for _ in 0..16 {
            let choice = policy.act(&obs, &mut rng).unwrap();
            assert_eq!(choice, reference.act(&obs, &mut original).unwrap());
            assert_eq!(rng, original);
            assert_eq!(policy.action_probability(&obs, &choice, &1), Some(0.));
        }
        assert_eq!(
            policy.evaluate_policy(&[query(Some(&1))]),
            Err(Error::IllegalAction)
        );
        let values = policy
            .evaluate_policy(&[query(Some(&3)), query(None)])
            .unwrap();
        assert_eq!(values[0].probability, 0.);
        assert_eq!(values[1].value, 5.);
        assert_eq!(
            policy.act(&Observation::new(1, [2]), &mut rng),
            Err(Error::IllegalAction)
        );
        assert_eq!(rng, original);
    }
}

#[test]
fn recorded_masks_must_cover_the_full_shape_and_all_positive_mass() {
    let pi = [1., 0., f64::from_bits(1), 1.];
    let policy = FrozenPolicy::from_columns(2, &pi, [0., 1.]).unwrap();
    for n in [0, 2, 3, 5] {
        assert_eq!(
            policy.clone().with_eligibility(vec![true; n]).unwrap_err(),
            Error::WrongValueCount
        );
    }
    assert_eq!(
        policy
            .with_eligibility(vec![true, true, false, true])
            .unwrap_err(),
        Error::IllegalAction
    );
}

#[test]
fn malformed_or_incomplete_snapshots_are_rejected_up_front() {
    for (a, pi, v) in [
        (0, vec![], vec![]),
        (1, vec![], vec![]),
        (2, vec![1.], vec![0.]),
        (1, vec![1.], vec![]),
        (1, vec![1.], vec![0., 1.]),
        (1, vec![1.], vec![f64::NAN]),
        (2, vec![1.1, -0.1], vec![0.]),
        (2, vec![0.5, 0.4], vec![0.]),
    ] {
        assert!(FrozenPolicy::from_columns(a, &pi, v).is_err());
    }
    let mut t = TrainingTargets {
        policy: vec![(2, 1.)],
        value: Some(1.),
    };
    let bad = |a, t: &TrainingTargets<usize>| {
        FrozenPolicy::from_targets(a, std::slice::from_ref(t)).unwrap_err()
    };
    assert_eq!(bad(usize::MAX, &t), Error::WrongValueCount);
    assert_eq!(bad(2, &t), Error::IllegalAction);
    t.value = None;
    assert_eq!(bad(3, &t), Error::NoActions);
    t.value = Some(f64::INFINITY);
    assert_eq!(bad(3, &t), Error::NonFinite);
    t.policy.clear();
    assert_eq!(bad(3, &t), Error::NoActions);
    let mut almost = FrozenPolicy::from_columns(1, &[1. - 1e-11], [1.]).unwrap();
    assert_eq!(
        almost
            .act(&Observation::new(0, [0]), &mut Rng::new(42))
            .unwrap()
            .info
            .probability,
        1.
    );
}

#[test]
fn regularized_actions_and_state_snapshots_agree_on_charges() {
    use crate::root::{PolicyCost, PriorUpdate, PriorValue};
    use crate::utility::ZeroSum;
    let beta = 3_f64.ln();
    let rule = PriorUpdate::new(beta).with_value(PriorValue::Soft);
    let mut frozen = FrozenActions::<f64>::from_visited_prior(
        3,
        &[0],
        &[1, 1, 0],
        &[0., 1., f64::NAN],
        &[1., 1., f64::NAN],
        rule,
    )
    .unwrap();
    let rows = [0, 1].map(|i| Transition {
        observation: Observation::new(0, [1, 0, 2]),
        action: i,
        info: (),
        next: Step::terminal(Observation::new(1, []), i as f64),
    });
    let config = TraceConfig::default();
    let values = reanalyze_vtrace(&rows, &mut frozen, config, |()| 0.25).unwrap();
    let charge = 0.75 - 2_f64.ln() / beta;
    let baseline = [0.75 - charge];
    let cost = [PolicyCost::from_units(0, PriorValue::Soft, charge, false).unwrap()];
    let mut dense = FrozenPolicy::from_columns(3, &[0.25, 0.75, 0.], baseline)
        .unwrap()
        .with_costs(&cost[..])
        .unwrap();
    let saved = reanalyze_vtrace(&rows, &mut dense, config, |()| 0.25).unwrap();
    assert_eq!(
        values,
        reanalyze_vtrace(&rows, &mut frozen.clone().into_policy(), config, |()| 0.25).unwrap()
    );
    for (i, (a, b)) in values.iter().zip(saved).enumerate() {
        assert!((a.target - (i as f64 - charge)).abs() < 1e-14);
        assert!((a.target - b.target).abs() < 1e-14);
    }
    let mut mode = frozen.into_mode().unwrap();
    let modes = reanalyze_vtrace(&rows, &mut mode, config, |()| 0.25).unwrap();
    assert_eq!([modes[0].target, modes[1].target], [1., 1.]);
    assert!(dense.with_costs(vec![]).is_err());
    assert!(
        FrozenActions::<ZeroSum>::from_visited_prior(1, &[0], &[1], &[1., -1.], &[1.], rule)
            .is_err()
    );
}

#[test]
fn marked_terminals_are_never_valid_policy_rows() {
    let rows = [None, Some(([1., 0.], 1.))];
    let mut policy = FrozenPolicy::from_states(2, rows).unwrap();
    let mut rng = Rng::new(1);
    assert_eq!(
        policy.act(&Observation::new(0, [0]), &mut rng),
        Err(Error::NoActions)
    );
    assert_eq!(
        policy
            .act(&Observation::new(1, [0]), &mut rng)
            .unwrap()
            .action,
        0
    );
    let fee = root::PolicyCost::from_units(0, root::PriorValue::Soft, 1., false).unwrap();
    assert!(policy.with_costs(vec![fee, fee]).is_err());
    for bad in [[0., 0.], [1., 1.], [f64::NAN, 1.]] {
        assert!(FrozenPolicy::from_states(2, [Some((bad, 1.))]).is_err());
    }
    assert!(FrozenPolicy::from_states(1, rows).is_err());
    assert!(FrozenPolicy::from_states(0, rows).is_err());
    assert!(FrozenPolicy::from_states(2, rows.into_iter().take(0)).is_err());
}

#[test]
fn a_batch_retains_charges_without_changing_the_sampling_rule() {
    let label = TrainingTargets {
        policy: vec![(0, 0.25), (1, 0.75)],
        value: Some(4.),
    };
    let fee = root::PolicyCost::from_units(0, root::PriorValue::Soft, 0.5, false).unwrap();
    let labels = [(label.clone(), fee), (label, root::PolicyCost::default())]
        .into_iter()
        .collect();
    let mut saved = FrozenPolicy::from_batch(2, labels).unwrap();
    let obs = [0, 1].map(|s| Observation::new(s, [0, 1]));
    let queries = obs.each_ref().map(|o| ActionQuery {
        seed: 0,
        observation: o,
        action: Some(&1),
    });
    for (selection, p) in [(Selection::Sample, 0.75), (Selection::Mode, 1.)] {
        saved = saved.with_selection(selection);
        let values = saved
            .evaluate_policy_costs(&queries)
            .unwrap()
            .into_rows()
            .collect::<Vec<_>>();
        assert_eq!(
            values[0],
            (
                PolicyEstimate {
                    value: 4.,
                    probability: p
                },
                fee
            )
        );
        assert_eq!(
            values[1],
            (
                PolicyEstimate {
                    value: 4.,
                    probability: p
                },
                root::PolicyCost::default()
            )
        );
    }
}
