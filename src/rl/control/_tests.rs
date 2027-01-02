use super::*;
use crate::rl::{End, Step, Transition};

fn sample() -> Transition<Discrete<u8, u8>, u8> {
    Transition {
        observation: Discrete::new(1, [5, 7]),
        action: 7,
        info: (),
        next: Step {
            observation: Discrete::new(2, [3, 2]),
            reward: -2.0,
            discount: 0.5,
            end: End::Truncated,
        },
    }
}

#[test]
fn a_masked_best_action_cannot_leak_into_the_bootstrap() {
    let mut q = QTable::new(-2.0).unwrap();
    q.set(2, 3, 10.0).unwrap();
    q.set(2, 4, 1000.0).unwrap();
    let row = sample();
    assert_eq!(q.values(&row.next.observation), [10.0, -2.0]);
    assert_eq!(q.greedy_value(&row.next.observation), Some(10.0));
    assert_eq!(q.greedy_value(&Discrete::new(2, [9])), Some(-2.0));
    assert_eq!(q.greedy_value(&Discrete::new(2, [])), None);
    assert_eq!(q, q.clone());
    assert_ne!(q, QTable::default());
    let first = q.q_learning(&row, 0.25, 0.8).unwrap();
    assert_eq!(
        first,
        Update {
            before: -2.0,
            target: 2.0,
            after: -1.0
        }
    );
    // Half uniform and half greedy gives the next action value 7.
    let second = q
        .expected_sarsa(&row, 0.5, 0.8, EpsilonGreedy::new(0.5).unwrap())
        .unwrap();
    assert!((second.target - 0.8).abs() < 1e-12);
    assert!((q.value(&1, &7) + 0.1).abs() < 1e-12);
    assert_eq!(q.entries().count(), 3);
}

#[test]
fn terminal_and_zero_discount_skip_the_missing_successor() {
    for (end, d, gamma) in [
        (End::Terminated, 1.0, 1.0),
        (End::Continuing, 0.0, 1.0),
        (End::Truncated, 1.0, 0.0),
    ] {
        let mut row = sample();
        row.next.end = end;
        row.next.discount = d;
        row.next.observation.actions.clear();
        let mut q = QTable::new(100.0).unwrap();
        assert_eq!(q.q_learning(&row, 1.0, gamma).unwrap().after, -2.0);
    }
}

#[test]
fn invalid_rows_do_not_create_or_replace_entries() {
    let mut q = QTable::default();
    let mut row = sample();
    for bad in [0.0, -1.0, 1.1, f64::NAN] {
        assert_eq!(
            q.q_learning(&row, bad, 1.0),
            Err(Error::InvalidLearningRate)
        );
    }
    for bad in [-0.1, 1.1, f64::NAN] {
        assert_eq!(q.q_learning(&row, 1.0, bad), Err(Error::InvalidDiscount));
        assert_eq!(EpsilonGreedy::new(bad), Err(Error::InvalidEpsilon));
    }
    row.next.observation.actions.clear();
    assert_eq!(q.q_learning(&row, 1.0, 1.0), Err(Error::NoActions));
    row.action = 2;
    assert_eq!(q.q_learning(&row, 1.0, 0.0), Err(Error::IllegalAction));
    assert_eq!(q.entries().count(), 0);
    assert!(QTable::<u8, u8>::new(f64::INFINITY).is_err());
    q.set(1, 7, -f64::MAX).unwrap();
    assert!(q.set(1, 7, f64::NAN).is_err());
    let mut row = sample();
    row.next.reward = f64::MAX;
    q.set(2, 3, f64::MAX).unwrap();
    assert_eq!(q.q_learning(&row, 0.5, 1.0), Err(Error::NonFinite));
    assert_eq!(q.value(&1, &7), -f64::MAX);
    assert_eq!(q.q_learning(&row, 0.5, 0.0).unwrap().after, 0.0);
}

#[test]
fn ties_share_only_the_greedy_mass() {
    let p = EpsilonGreedy::new(0.3).unwrap();
    let obs = Discrete::new((), [0, 1, 2]);
    let mut counts = [0; 3];
    let mut rng = Rng::new(90);
    for _ in 0..30_000 {
        let row = p.choose(&obs, &[3.0, -4.0, 3.0], &mut rng).unwrap();
        let expected = if row.action == 1 { 0.1 } else { 0.45 };
        assert!((row.info.probability - expected).abs() < 1e-14);
        counts[row.action] += 1;
    }
    for (actual, expected) in counts.into_iter().zip([13500_i32, 3000, 13500]) {
        assert!((actual - expected).abs() < 420);
    }
    assert_eq!(p.epsilon(), 0.3);
    let uniform = EpsilonGreedy::UNIFORM;
    assert_eq!(uniform.expected(&[f64::MAX, -f64::MAX]).unwrap(), 0.0);
    assert_eq!(uniform.expected(&[f64::MAX; 3]).unwrap(), f64::MAX);
    assert_eq!(uniform.expected(&[]), Err(Error::NoActions));
    assert_eq!(
        uniform
            .choose(&obs, &[1.0, 2.0, 3.0], &mut rng)
            .unwrap()
            .info
            .probability,
        1.0 / 3.0
    );
}

#[test]
fn invalid_action_lists_and_values_are_rejected_before_drawing() {
    let mut rng = Rng::new(2);
    let before = rng.clone();
    for n in [2, 16, 17, 33] {
        let mut actions: Vec<_> = (0..n).collect();
        assert!(Discrete::new((), actions.clone()).check_actions().is_ok());
        actions[n - 1] = 0;
        assert_eq!(
            Discrete::new((), actions).check_actions(),
            Err(Error::DuplicateAction)
        );
    }
    let obs = Discrete::new((), [1]);
    let p = EpsilonGreedy::GREEDY;
    assert_eq!(p.choose(&obs, &[], &mut rng), Err(Error::WrongValueCount));
    assert_eq!(p.choose(&obs, &[f64::NAN], &mut rng), Err(Error::NonFinite));
    assert_eq!(rng.index(0), None);
    assert_eq!(rng, before);
}

#[test]
fn batch_updates_use_previous_rows_and_a_failure_does_not_commit_the_prefix() {
    use crate::rl::training::Learner;
    let row = sample();
    let mut following = sample();
    following.observation = row.next.observation.clone();
    following.action = 2;
    following.next = Step::terminal(Discrete::new(0, []), 7.0);
    let mut invalid = row.clone();
    invalid.next.reward = f64::NAN;
    let mut table = QTable::new(1.0).unwrap();
    table.set(1, 7, 3.0).unwrap();
    let mut reference = table.clone();
    let target = EpsilonGreedy::new(0.25).unwrap();
    assert_eq!(
        table
            .learner(0.3, 0.8, target)
            .unwrap()
            .update(&[&row, &following, &invalid]),
        Err(Error::NonFinite)
    );
    assert_eq!(table.entries().count(), 1);
    assert_eq!(table.value(&1, &7), 3.0);
    let batch = [&row, &following, &row, &row];
    let want = batch
        .iter()
        .map(|&r| reference.expected_sarsa(r, 0.3, 0.8, target).unwrap())
        .collect::<Vec<_>>();
    let got = table
        .learner(0.3, 0.8, target)
        .unwrap()
        .update(&batch)
        .unwrap();
    assert_eq!(got, want);
    for (s, a, q) in reference.entries() {
        assert_eq!(table.value(s, a), q);
    }
    assert_eq!(table.entries().count(), 2);
}

#[test]
fn table_policy_uses_the_same_streams_in_a_batch() {
    use crate::rl::{Env, Runner, step_batch};
    #[derive(Default)]
    struct Bandit;
    impl Env for Bandit {
        type Observation = Discrete<u8, u8>;
        type Action = u8;
        type Reward = f64;
        type Error = std::convert::Infallible;
        fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, Self::Error> {
            Ok(sample().observation)
        }
        fn step(&mut self, a: &u8, _: &mut Rng) -> Result<Step<Self::Observation>, Self::Error> {
            Ok(Step::terminal(Discrete::new(0, []), f64::from(*a)))
        }
    }
    let mut table = QTable::default();
    table.set(1, 7, 30.0).unwrap();
    let mut actor = table.policy(EpsilonGreedy::new(0.8).unwrap());
    let mut rows = Vec::new();
    let mut lanes = (0..12)
        .map(|seed| Runner::new(Bandit, seed))
        .collect::<Vec<_>>();
    step_batch(&mut lanes, &mut actor, &mut rows).unwrap();
    for (seed, row) in rows.into_iter().enumerate() {
        assert_eq!(
            row,
            Runner::new(Bandit, seed as u64).step(&mut actor).unwrap()
        );
    }
}

#[test]
fn selection_and_backup_match_materialized_values_for_small_and_large_masks() {
    use crate::rl::Policy;
    let policy = EpsilonGreedy::new(0.37).unwrap();
    let mut actual = Rng::new(221);
    let mut reference = actual.clone();
    for count in [1, 2, 16, 17, 97] {
        let mut table = QTable::new(-3.0).unwrap();
        let mut row = sample();
        row.next.observation.actions = (0..count).rev().collect();
        for a in (0..count).step_by(2) {
            table.set(2, a, f64::from(a % 7)).unwrap();
        }
        let obs = &row.next.observation;
        let values = table.values(obs);
        for _ in 0..50 {
            let choice = table.policy(policy).act(obs, &mut actual).unwrap();
            assert_eq!(choice, policy.choose(obs, &values, &mut reference).unwrap());
        }
        assert_eq!(actual, reference);
        let q = table.expected_sarsa(&row, 1.0, 0.9, policy).unwrap();
        assert_eq!(
            q.target,
            0.45_f64.mul_add(policy.expected(&values).unwrap(), -2.)
        );
    }
}

#[test]
fn table_sweeps_match_counted_branches_and_keep_the_first_zero() {
    use crate::root::Branch;
    let mut table = QTable::new(-1.).unwrap();
    table.set(0, 0, 0.).unwrap();
    table.set(0, 1, -0.).unwrap();
    for width in [2, 16, 17, 64, 65] {
        let mut obs = Discrete::new(0, (0..width).collect::<Vec<_>>());
        for sign in [0.0_f64, -0.0] {
            assert_eq!(table.greedy_value(&obs).unwrap().to_bits(), sign.to_bits());
            for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
                assert_eq!(
                    table.expected_value(&obs, rule).unwrap().to_bits(),
                    sign.to_bits()
                );
            }
            for rule in [
                Rule::Argmax,
                Rule::GREEDY,
                Rule::Visits,
                Rule::Elite(2),
                Rule::Boltzmann(0.25),
            ] {
                let expected = rule
                    .targets(
                        0,
                        obs.actions
                            .iter()
                            .map(|&a| Branch::new(a, table.value(&0, &a))),
                    )
                    .unwrap();
                let actual = table.targets_with(&obs, rule).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(
                    actual.value.unwrap().to_bits(),
                    expected.value.unwrap().to_bits()
                );
            }
            obs.actions.reverse();
        }
    }
}

#[test]
fn boltzmann_weights_handle_ties_extremes_and_invalid_rows() {
    for t in [0., -1., f64::INFINITY, f64::NAN] {
        assert_eq!(Boltzmann::new(t).unwrap_err(), Error::InvalidTemperature);
    }
    let rule = Boltzmann::new(1.).unwrap();
    assert_eq!(rule.normalize(&mut []), Err(Error::NoActions));
    let mut invalid = [3., f64::INFINITY];
    assert_eq!(rule.normalize(&mut invalid), Err(Error::NonFinite));
    assert_eq!(invalid, [3., f64::INFINITY]);
    let mut scores = [f64::MAX, f64::MAX, -f64::MAX];
    rule.normalize(&mut scores).unwrap();
    assert_eq!(scores[0], scores[1]);
    assert!(scores[2] as f32 > 0.);
    let mut scores = [f64::MAX, -f64::MAX];
    Boltzmann::new(f64::MAX)
        .unwrap()
        .normalize(&mut scores)
        .unwrap();
    assert!((scores[0] - 1. / (1. + (-2.0_f64).exp())).abs() < 1e-12);
}

#[test]
fn target_estimates_match_the_sampling_probability_with_ties_and_masks() {
    let mut table = QTable::new(-2.).unwrap();
    table.set(4, 2, 100.).unwrap();
    table.set(4, 3, 1.).unwrap();
    table.set(4, 1, 1.).unwrap();
    let obs = Discrete::new(4, [1, 3, 0]);
    let mut rng = Rng::new(54);
    for epsilon in [0., 0.125, 0.75, 1.] {
        let policy = EpsilonGreedy::new(epsilon).unwrap();
        for _ in 0..20 {
            let decision = policy.choose(&obs, &table.values(&obs), &mut rng).unwrap();
            let e = table
                .action_estimate(&obs, &decision.action, policy)
                .unwrap();
            assert_eq!(e.probability, decision.info.probability);
            assert_eq!(e.q, table.value(&4, &decision.action));
            assert_eq!(e.value, table.expected_value(&obs, policy).unwrap());
            let one = crate::rl::returns::Lambda::new(1.).unwrap();
            assert_eq!(
                e.retrace(decision.info.probability).coefficient(one),
                Ok(1.)
            );
            assert_eq!(e.tree_backup().coefficient(one), Ok(e.probability));
        }
        assert_eq!(
            table.action_estimate(&obs, &2, policy),
            Err(Error::IllegalAction)
        );
        assert_eq!(policy.action_estimate(&[0.], 1), Err(Error::IllegalAction));
    }
}

#[test]
fn every_sweep_is_available_to_the_learner() {
    use crate::rl::training::Learner;
    let mut table = QTable::default();
    table.set(2, 3, 9.).unwrap();
    table.set(2, 2, -2.).unwrap();
    table.set(2, 7, 200.).unwrap();
    let row = sample();
    let obs = &row.next.observation;
    for policy in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.7),
        Rule::Elite(2),
        Rule::Boltzmann(2.8),
    ] {
        let targets = table.targets_with(obs, policy).unwrap();
        let reference = targets.value.unwrap();
        assert!((table.expected_value(obs, policy).unwrap() - reference).abs() < 1e-14);
        for &(action, p) in &targets.policy {
            let e = table.action_estimate(obs, &action, policy).unwrap();
            let expected = if matches!(policy, Rule::EpsilonGreedy(_)) {
                p
            } else {
                targets
                    .probability_of(root::Selection::Sample, |&a| a == action)
                    .unwrap()
            };
            assert_eq!(e.probability, expected);
            assert!((e.value - reference).abs() < 1e-14);
        }
        let mut batch = table.clone();
        let result = table.expected_sarsa(&row, 0.5, 0.8, policy).unwrap();
        assert!((result.target - row.next.backup(0.8).apply(reference)).abs() < 1e-14);
        assert_eq!(
            batch
                .learner(0.5, 0.8, policy)
                .unwrap()
                .update(&[&row])
                .unwrap(),
            [result]
        );
        assert_eq!(batch, table);
    }
    let old = table.clone();
    assert!(matches!(
        table.learner(1., 1., Rule::Boltzmann(0.)),
        Err(Error::InvalidRule)
    ));
    let mut thin = sample();
    thin.next.observation.actions.truncate(1);
    assert_eq!(
        table
            .learner(1., 1., Rule::Elite(2))
            .unwrap()
            .update(&[&row, &thin]),
        Err(Error::InvalidRule)
    );
    assert_eq!(table, old);
    thin.next.end = End::Terminated;
    assert_eq!(
        table
            .expected_sarsa(&thin, 1., 1., Rule::Elite(2))
            .unwrap()
            .target,
        thin.next.reward
    );
}

#[test]
fn complete_search_targets_skip_the_step_and_commit_atomically() {
    let mut row = sample();
    row.next.discount = f64::NAN;
    row.next.reward = f64::NAN;
    row.next.observation.actions.clear();
    let mut table = QTable::default();
    let rows = [&row, &row];
    for labels in [&[4.][..], &[4., f64::INFINITY]] {
        assert!(table.update_returns(&rows, labels, 0.5).is_err());
    }
    let mut invalid = row.clone();
    invalid.action = 99;
    assert_eq!(
        table.update_returns(&[&row, &invalid], &[4., 3.], 1.),
        Err(Error::IllegalAction)
    );
    assert_eq!(
        table.update_returns(&rows, &[4., 3.], 0.),
        Err(Error::InvalidLearningRate)
    );
    assert_eq!(table.entries().count(), 0);
    assert_eq!(
        table.update_returns(&rows, &[4., 8.], 0.5).unwrap(),
        [
            Update {
                before: 0.,
                target: 4.,
                after: 2.
            },
            Update {
                before: 2.,
                target: 8.,
                after: 5.
            }
        ]
    );
    assert_eq!(table.value(&1, &7), 5.);
}

#[test]
fn collection_and_reanalysis_agree_for_all_root_rules() {
    use crate::rl::{ActionEvaluator, ActionQuery, Policy};
    let mut table = QTable::new(1.).unwrap();
    let obs = Discrete::new(3, [2, 1, 6, 4]);
    for a in [2, 6] {
        table.set(3, a, 3.).unwrap();
    }
    table.set(3, 5, 1000.).unwrap();
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.4),
        Rule::Elite(3),
        Rule::Boltzmann(0.6),
    ] {
        let mut random = Rng::new(1518);
        let mut policy = table.policy(rule);
        let expected = table.targets_with(&obs, rule).unwrap();
        for _ in 0..64 {
            let decision = policy.act(&obs, &mut random).unwrap();
            let row = policy
                .evaluate_actions(&[ActionQuery {
                    observation: &obs,
                    action: Some(&decision.action),
                    seed: 0,
                }])
                .unwrap()[0];
            assert_eq!(row.probability, decision.info.probability);
            assert_eq!(row.q, table.value(&3, &decision.action));
            assert!((row.value - expected.value.unwrap()).abs() < 1e-14);
        }
    }
    assert!(matches!(
        table.policy(Rule::Elite(5)).act(&obs, &mut Rng::new(0)),
        Err(Error::InvalidRule)
    ));
}

mod prior;
