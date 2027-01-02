use super::*;
use arbolearn::rl::control::Scorer;

fn fixed_pair(rule: Rule) -> Dqn<Scores> {
    let device = device();
    let mut net = Dqn::new(
        Scores::new(&device, [3., 1., 1.]),
        &device,
        DqnConfig {
            gamma: 0.5,
            rule,
            sync_every: 2,
            ..Default::default()
        },
    )
    .unwrap();
    net.target = Scores::new(&device, [6., 12., -4.]);
    net
}

#[test]
fn snapshot_scores_validate_the_batch_and_keep_legal_order() -> Result<(), Error> {
    use arbolearn::rl::control::Scores as LegalScores;
    use std::sync::atomic::Ordering::Relaxed;

    let learner = fixed_pair(Rule::Double);
    let mut snapshot = learner.target_policy(RootRule::Argmax);
    let evaluated = learner.target.evaluated.clone();
    let a = Discrete::new(vec![1.], [2, 1]);
    let b = Discrete::new(vec![-2.], [0]);
    let c = Discrete::new(vec![0.5], [1, 0, 2]);
    let batch = [&a, &b, &c];
    assert!(snapshot.scores(&batch[..0])?.is_empty());
    for (bad, error) in [
        (
            Discrete::new(vec![], [3, 3]),
            Error::Control(DataError::DuplicateAction),
        ),
        (Discrete::new(vec![], [3]), Error::ActionSlot),
        (Discrete::new(vec![f32::NAN], [1]), Error::Observation),
    ] {
        assert_eq!(snapshot.scores(&[&a, &bad]), Err(error));
    }
    assert_eq!(evaluated.load(Relaxed), 0);
    let legal = |values| LegalScores::<usize> { player: 0, values };
    assert_eq!(
        snapshot.scores(&batch)?,
        [
            legal(vec![(2, -4.), (1, 12.)]),
            legal(vec![(0, -12.)]),
            legal(vec![(1, 6.), (0, 3.), (2, -2.)]),
        ]
    );
    assert_eq!(evaluated.load(Relaxed), batch.len());
    assert_eq!(
        snapshot.values(&batch)?,
        [vec![-4., 12.], vec![-12.], vec![6., 3., -2.]]
    );
    Ok(())
}

#[test]
fn learner_device_readout_matches_sparse_roots_with_masks_and_boundary_ties() {
    use arbolearn::rl::control::ValuePolicy;

    let tie = row();
    let mut full = row();
    full.next.observation.actions = vec![1, 0, 2];
    let mut inverse = row();
    inverse.next.observation = Discrete::new(vec![-1.], [2, 0, 1]);
    let mut terminal = row();
    terminal.next = Step::terminal(Discrete::new(vec![], []), -7.);
    let mut zero = row();
    zero.next.discount = 0.;
    zero.next.observation = Discrete::new(vec![], []);
    let batch = [&tie, &full, &inverse, &terminal, &zero];
    let live = [&tie, &full, &inverse].map(|r| &r.next.observation);
    for mode in [Rule::Dqn, Rule::Double] {
        let learner = fixed_pair(mode);
        for rule in [
            RootRule::GREEDY,
            RootRule::Argmax,
            RootRule::Visits,
            RootRule::EpsilonGreedy(1.),
            RootRule::EpsilonGreedy(0.25),
            RootRule::Elite(1),
            RootRule::Elite(2),
            RootRule::Boltzmann(0.5),
            RootRule::Boltzmann(1.5),
            RootRule::Boltzmann(f64::MIN_POSITIVE),
            RootRule::Boltzmann(f64::MAX),
        ] {
            let labels = match mode {
                Rule::Dqn => ValuePolicy::new(learner.target_policy(rule), rule)
                    .targets(&live)
                    .unwrap(),
                Rule::Double => learner.double_policy(rule).targets(&live).unwrap(),
            };
            let targets = learner.targets_with_rule(&batch, rule).unwrap();
            if rule == RootRule::Argmax {
                assert_eq!(targets, learner.targets(&batch).unwrap());
            }
            for ((&actual, expected), row) in targets.iter().zip(labels).zip(&batch) {
                let target = row.next.backup(0.5).apply(expected.value.unwrap());
                assert!(
                    (f64::from(actual) - target).abs() < 2e-6,
                    "{mode:?} {rule:?}: {actual} vs {target}"
                );
            }
            assert_eq!(targets[3..], [-7., 1.]);
        }
        let expected = if mode == Rule::Dqn { 4. } else { 2. };
        assert_eq!(
            learner
                .targets_with_rule(&[&tie], RootRule::GREEDY)
                .unwrap(),
            [expected]
        );
    }
}

#[test]
fn invalid_policy_never_advances_adam_and_a_root_update_matches_regression() {
    let mut learner = fixed_pair(Rule::Double);
    let mut regression = fixed_pair(Rule::Double);
    let data = row();
    let mut other = row();
    other.action = 1;
    other.next.observation.actions = vec![0, 1, 2];
    let rows = [&other, &data];
    for invalid in [
        RootRule::Elite(3),
        RootRule::Boltzmann(0.),
        RootRule::EpsilonGreedy(f64::NAN),
    ] {
        assert_eq!(
            learner.update_with_rule(&rows, invalid),
            Err(Error::Control(DataError::InvalidRule))
        );
    }
    assert_eq!(learner.updates(), 0);
    for rule in [
        RootRule::Elite(2),
        RootRule::EpsilonGreedy(0.5),
        RootRule::Boltzmann(1.),
    ] {
        let values = learner
            .targets_with_rule(&rows, rule)
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let updated = learner.update_with_rule(&rows, rule).unwrap();
        let expected = regression.update_returns(&rows, &values).unwrap();
        assert_eq!(updated, expected);
        assert_eq!(updated.synced, updated.step == 2);
        for a in [false, true] {
            let predictions = |net: &Dqn<Scores>| {
                let snapshot = if a {
                    net.policy(rule)
                } else {
                    net.target_policy(rule)
                };
                snapshot
                    .values(&[&data.observation, &other.next.observation])
                    .unwrap()
            };
            assert_eq!(predictions(&learner), predictions(&regression));
        }
    }
}

#[test]
fn large_common_offsets_tiny_temperatures_and_masks_preserve_the_policy() {
    let mut learner = fixed_pair(Rule::Double);
    let device = device();
    let data = row();
    let next = |net: &Dqn<Scores>, t| {
        net.targets_with_rule(&[&data], RootRule::Boltzmann(t))
            .unwrap()[0]
    };
    let offset = 1_000_000_f32;
    let above = f32::from_bits(offset.to_bits() + 1);
    learner.online = Scores::new(&device, [f32::MAX, above, offset]);
    for t in [1.01, 3.3, 12.2, 0.01, f64::MIN_POSITIVE, f64::MAX] {
        let p = 1. / (1. + (-f64::from(above - offset) / t).exp());
        // The reward cancels 1/4 of the lower frozen score (-4).
        assert!((f64::from(next(&learner, t)) - 4. * p).abs() < 2e-6);
    }
    learner.online = Scores::new(&device, [0., f32::MAX, -f32::MAX]);
    for ratio in [0.5, 1., 5.] {
        let p = 1. / (1. + (-2_f64 / ratio).exp());
        assert!((f64::from(next(&learner, f64::from(f32::MAX) * ratio)) - 4. * p).abs() < 2e-6);
    }
}

#[test]
fn invalid_predictions_do_not_disappear_at_selection_or_leak_from_padding() {
    let mut learner = fixed_pair(Rule::Double);
    let device = device();
    let data = row();
    for invalid in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        learner.online = Scores::new(&device, [0., invalid, 1.]);
        learner.target = Scores::new(&device, [invalid, 12., -4.]);
        // Visits ignore the online network and the frozen invalid slot is masked.
        assert_eq!(
            learner
                .targets_with_rule(&[&data], RootRule::Visits)
                .unwrap(),
            [2.]
        );
        assert!(matches!(
            learner.targets_with_rule(&[&data], RootRule::GREEDY),
            Err(Error::Output)
        ));
        learner.target = Scores::new(&device, [0., invalid, 1.]);
        assert!(matches!(
            learner.targets_with_rule(&[&data], RootRule::Visits),
            Err(Error::Output)
        ));
    }
}

#[test]
fn masked_backups_validate_legal_branches_and_snapshots_validate_the_full_head() {
    use arbolearn::rl::returns::{TraceError, bootstrap_returns};
    use arbolearn::root::{Error as RootError, masked_argmax};

    // All weights are finite. Doubling the feature overflows only slot zero, which loses even if the observation makes it legal.
    let device = device();
    let valid = row();
    let mut masked = row();
    masked.next.observation.state[0] = 2.;
    let mut exposed = masked.clone();
    exposed.next.observation.actions.push(0);
    let mut closed = exposed.clone();
    closed.next.discount = 0.;
    let online = [f64::NEG_INFINITY, 2., 6.];
    let target = [f64::NEG_INFINITY, 14., 2.];
    for mode in [Rule::Dqn, Rule::Double] {
        let mut learner = fixed_pair(mode);
        learner.online = Scores::new(&device, [-f32::MAX, 1., 3.]);
        learner.target = Scores::new(&device, [-f32::MAX, 7., 1.]);
        let selector = if mode == Rule::Dqn { &target } else { &online };
        let (_, q) = masked_argmax(selector, Some(&target), Some(&[false, true, true])).unwrap();
        let value = masked.next.backup(learner.config().gamma).apply(q);
        assert_eq!(
            learner.targets(&[&masked, &closed]).unwrap(),
            [value as f32, 1.]
        );
        assert_eq!(
            masked_argmax(selector, Some(&target), None),
            Err(RootError::NonFinite)
        );
        assert_eq!(learner.targets(&[&masked, &exposed]), Err(Error::Output));

        for (mut snapshot, good) in [
            (learner.policy(RootRule::Argmax), [3., 1.]),
            (learner.target_policy(RootRule::Argmax), [1., 7.]),
        ] {
            let obs = &valid.next.observation;
            let bad = &masked.next.observation;
            assert_eq!(snapshot.values(&[obs, bad]), Err(Error::Output));
            assert_eq!(snapshot.scores(&[obs, bad]), Err(Error::Output));
            assert_eq!(
                bootstrap_returns([&masked.next, &closed.next], &mut snapshot, 0.5, 7, None),
                Err(TraceError::Prediction(Error::Output))
            );
            let mut rng = Rng::new(13);
            let before = rng.clone();
            assert!(matches!(snapshot.act(bad, &mut rng), Err(Error::Output)));
            assert_eq!(rng, before);
            assert_eq!(snapshot.values(&[obs]).unwrap()[0], good);
            // A closed edge bypasses prediction, even for a strict snapshot.
            assert_eq!(
                bootstrap_returns([&closed.next], &mut snapshot, 0.5, 7, None).unwrap(),
                [1.]
            );
        }
    }
}

#[test]
fn constant_extreme_target_rows_stay_representable() {
    let mut learner = fixed_pair(Rule::Double);
    let device = device();
    let mut data = row();
    data.next.observation.actions = vec![0, 1, 2];
    for m in [-f32::MAX, f32::MAX] {
        learner.target = Scores::new(&device, [m, m, m]);
        for r in [
            RootRule::Visits,
            RootRule::EpsilonGreedy(0.15),
            RootRule::Boltzmann(0.7),
        ] {
            let v = learner.targets_with_rule(&[&data], r).unwrap()[0];
            assert!((v / m - 0.25).abs() < 1e-6);
        }
    }
}

#[test]
fn explicit_mlp_reads_close_logits_and_preserves_its_checkpoint_mode() {
    let d = device();
    let above = f32::from_bits(1_000_000_f32.to_bits() + 1);
    let head = crate::MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 3,
        data: vec![1., 0., 0., f64::from(above), 1_000_000., 0., 0., 0.],
    };
    let net = Mlp::from_weights(&head, &d).unwrap().with_reductions();
    assert_eq!(net.export().unwrap(), head);
    let mut agent = Dqn::new(net, &d, DqnConfig::default()).unwrap();
    let data = row();
    assert_eq!(
        agent
            .policy(RootRule::GREEDY)
            .values(&[&data.observation])
            .unwrap(),
        [vec![1_000_000., f64::from(above)]]
    );
    let make = |seed| Mlp::new(1, 4, 3, &d, seed).unwrap().with_reductions();
    let config = DqnConfig {
        sync_every: 2,
        ..Default::default()
    };
    agent = Dqn::new(make(21), &d, config).unwrap();
    let rows = [&data, &data];
    let rule = RootRule::Boltzmann(1.2);
    let first = agent.update_with_rule(&rows, rule).unwrap();
    assert_eq!(first.step, 1);
    let checkpoint = agent.checkpoint().unwrap();
    let mut ordinary = Dqn::new(Mlp::new(1, 4, 3, &d, 8).unwrap(), &d, config).unwrap();
    assert!(ordinary.restore(&checkpoint).is_err());
    let mut resumed = Dqn::new(make(8), &d, config).unwrap();
    resumed.restore(&checkpoint).unwrap();
    let second = resumed.update_with_rule(&rows, rule).unwrap();
    assert!(second.synced);
    assert_eq!(second, agent.update_with_rule(&rows, rule).unwrap());
    assert_eq!(
        resumed.model().export().unwrap(),
        agent.model().export().unwrap()
    );
}

#[test]
fn single_head_greedy_backups_read_the_exact_maximum_and_check_every_legal_score() {
    let mut learner = fixed_pair(Rule::Dqn);
    let device = device();
    let masked = row();
    let mut full = row();
    full.next.observation.actions.push(0);
    // The continuation is 1/4. Rounding three copies of 7/3 to f32
    // before summing them spoils exact cancellation with the reward.
    full.next.reward = -1.75;
    let rules = [RootRule::Argmax, RootRule::GREEDY, RootRule::Elite(1)];
    learner.target = Scores::new(&device, [7.; 3]);
    for rule in rules {
        assert_eq!(learner.targets_with_rule(&[&full], rule).unwrap(), [0.]);
    }
    for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        learner.target = Scores::new(&device, [bad, -2., -4.]);
        for rule in rules {
            assert_eq!(learner.targets_with_rule(&[&masked], rule).unwrap(), [0.5]);
            assert_eq!(
                learner.targets_with_rule(&[&masked, &full], rule),
                Err(Error::Output)
            );
        }
    }
}

#[test]
fn double_dqn_resolves_ties_in_legal_order_on_the_training_device_and_at_a_leaf() {
    let learner = fixed_pair(Rule::Double);
    let first = row();
    let mut other = row();
    other.next.observation.actions.reverse();
    let rows = [&first, &other];
    assert_eq!(learner.targets(&rows).unwrap(), [0., 4.]);
    for rule in [RootRule::GREEDY, RootRule::Elite(1)] {
        assert_eq!(learner.targets_with_rule(&rows, rule).unwrap(), [2., 2.]);
    }
    let labels = learner
        .double_policy(RootRule::Argmax)
        .targets(&rows.map(|r| &r.next.observation))
        .unwrap();
    assert_eq!(labels[0].value, Some(-4.));
    assert_eq!(labels[1].value, Some(12.));
    assert_eq!(labels[0].policy, [(2, 1.), (1, 0.)]);
    assert_eq!(labels[1].policy, [(1, 1.), (2, 0.)]);
}

#[test]
fn default_updates_keep_the_first_legal_maximum_across_rates_and_weights() -> Result<(), Error> {
    let mut first = row();
    let mut other = row();
    other.next.observation.actions.reverse();
    // Predictions [3, 1] make the Huber loss sensitive to swapping the two targets.
    first.observation.state = vec![3.];
    let rows = [&first, &other];
    let mut learner = fixed_pair(Rule::Double);
    assert_eq!(learner.targets(&rows)?, [0., 4.]);
    let expected = fixed_pair(Rule::Double).update_with_rule(&rows, RootRule::Argmax)?;
    assert_eq!(expected.loss, 2.5);
    assert_eq!(learner.update(&rows)?, expected);
    assert_eq!(
        fixed_pair(Rule::Double).update_with_rate(&rows, 0.01)?,
        expected
    );
    let weighted = fixed_pair(Rule::Double).update_weighted(&rows, &[0.5, 1.5])?;
    assert_eq!(weighted.errors, [-3., 3.]);
    assert_eq!(weighted.update, expected);
    Ok(())
}

#[test]
fn both_q_learners_evaluate_only_live_roots_and_restore_replay_order() {
    use arbolearn::root::{BranchRule, PriorUpdate};
    use std::sync::atomic::Ordering::Relaxed;

    let live = row();
    let mut other = row();
    other.next.observation = Discrete::new(vec![-1.], [1, 0, 2]);
    other.next.end = End::Continuing;
    let mut closed = row();
    closed.next = Step::terminal(Discrete::new(vec![], []), 7.);
    let mut zero = row();
    zero.next.reward = -3.;
    zero.next.discount = 0.;
    zero.next.observation = Discrete::new(vec![f32::NAN], []);
    let mixed = [&closed, &other, &zero, &live, &closed];
    for source in [Rule::Dqn, Rule::Double] {
        let learner = fixed_pair(source);
        let count = || {
            (
                learner.online.evaluated.swap(0, Relaxed),
                learner.target.evaluated.swap(0, Relaxed),
            )
        };
        let _ = count();
        for rule in [
            BranchRule::from(RootRule::Argmax),
            RootRule::Elite(1).into(),
            RootRule::Visits.into(),
            RootRule::EpsilonGreedy(1.).into(),
            PriorUpdate::new(0.5).with_max_kl(0.).into(),
            PriorUpdate::new(0.5).with_max_kl(0.05).into(),
        ] {
            assert_eq!(
                learner.targets_with_rule(&[&zero, &closed], rule).unwrap(),
                [-3., 7.]
            );
            assert_eq!(count(), (0, 0));
            let labels = learner.targets_with_rule(&mixed, rule).unwrap();
            let selects = source == Rule::Double && rule.uses_scores();
            assert_eq!(count(), (if selects { 2 } else { 0 }, 2));
            let compact = learner.targets_with_rule(&[&other, &live], rule).unwrap();
            assert_eq!(labels, [7., compact[0], -3., compact[1], 7.]);
            assert_eq!(count(), (if selects { 2 } else { 0 }, 2));
        }
    }
}

#[test]
fn equal_payoffs_cancel_the_reward_without_changing_a_close_decision() -> Result<(), Error> {
    let d = device();
    // At x=0 action 1 leads by 2^-18. At x=1 every action pays seven.
    let gap = 2f64.powi(-18);
    let initial = crate::MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 3,
        data: vec![1., 0., 7., 7. - gap, 7., 0., gap, 0.],
    };
    let model = Mlp::from_weights(&initial, &d)?.with_reductions();
    let config = DqnConfig {
        gamma: 0.5,
        ..Default::default()
    };
    let agent = Dqn::new(model, &d, config)?;
    let mut live = row();
    live.observation.state = vec![0.];
    live.next.observation.actions.push(0);
    live.next.reward = -1.75;

    let rules = [RootRule::Visits, RootRule::GREEDY, RootRule::Boltzmann(1.)];
    for rule in rules {
        let mut trained = agent.clone();
        let report = trained.update_with_rule(&[&live], rule)?;
        let scores = trained
            .policy(RootRule::Argmax)
            .values(&[&live.observation])?;
        assert_eq!(scores, [vec![0., gap]]);
        assert_eq!(report.loss, 0.);
    }
    Ok(())
}
