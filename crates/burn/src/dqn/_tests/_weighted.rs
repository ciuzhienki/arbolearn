use super::*;
use arbolearn::rl::training::{PrioritizedTrainer, ReplayConfig};
use std::num::NonZeroU64;

fn learner() -> Dqn<Scores> {
    let dev = device();
    let online = Scores::new(&dev, [100., 1., 4.]);
    let mut agent = Dqn::new(
        online,
        &dev,
        DqnConfig {
            gamma: 0.8,
            learning_rate: 0.02,
            sync_every: 2,
            rule: Rule::Double,
        },
    )
    .unwrap();
    agent.target = Scores::new(&dev, [50., 10., -5.]);
    agent
}

fn weights(agent: &Dqn<Scores>) -> Vec<f32> {
    read(agent.model().weights.val()).unwrap()
}

#[test]
fn unit_weights_reproduce_both_update_paths_and_sync_clock() -> Result<(), Error> {
    let mut plain = learner();
    let mut weighted = learner();
    let a = row();
    let mut b = row();
    b.next = Step::terminal(Discrete::new(Vec::new(), []), 4.5);
    let rows = [&a, &b, &a];
    let one = weighted.update_weighted(&rows, &[1.; 3])?;
    assert_eq!(one.errors, [-5., 0.5, -5.]);
    assert_eq!(one.update, plain.update(&rows)?);
    assert_eq!(weights(&plain), weights(&weighted));
    assert!(!one.update.synced);
    let before = weights(&weighted);
    let two = weighted.update_weighted_with_rule(&rows, &[1.; 3], RootRule::Visits)?;
    assert_eq!(two.errors[0], 2. - before[2]);
    assert_eq!(two.update, plain.update_with_rule(&rows, RootRule::Visits)?);
    assert!(two.update.synced);
    assert_eq!(weights(&plain), weights(&weighted));
    let targets = [0.25, 42., -3.];
    let three = weighted.update_weighted_returns(&rows, &targets, &[1.; 3])?;
    assert_eq!(three.update, plain.update_returns(&rows, &targets)?);
    assert_eq!(weights(&plain), weights(&weighted));
    Ok(())
}

#[test]
fn uneven_shards_use_the_global_sample_count_and_original_order() -> Result<(), Error> {
    let mut agent = learner();
    agent.set_replicas(&[device(), device()]);
    let a = row();
    let rows = [&a; 5];
    let targets = [6., 3.5, 12., 0., 5.];
    let importance = [1., 2., 0., 0.25, 2.];
    let step = agent.update_weighted_returns(&rows, &targets, &importance)?;
    assert_eq!(step.errors, [2., -0.5, 8., -4., 1.]);
    assert!((step.update.loss - 0.725).abs() < 2e-6);
    assert!(weights(&agent)[2] > 4.);
    let mut single = learner();
    let other = single.update_weighted_returns(&rows, &targets, &importance)?;
    assert_eq!(step.errors, other.errors);
    for (a, b) in weights(&agent).into_iter().zip(weights(&single)) {
        assert!((a - b).abs() < 2e-6);
    }

    let mut varied = vec![row(); 5];
    for (r, y) in varied.iter_mut().zip(targets) {
        r.next = Step::terminal(Discrete::new(Vec::new(), []), y);
    }
    let before = weights(&agent)[2];
    let rows = varied.iter().collect::<Vec<_>>();
    let step = agent.update_weighted(&rows, &[0., 0., 1., 1., 1.])?;
    assert_eq!(step.errors, targets.map(|y| y as f32 - before));
    assert!(step.update.synced);
    Ok(())
}

#[test]
fn reject_bad_weights_or_a_bad_final_shard_before_any_update() {
    let mut agent = learner();
    agent.set_replicas(&[device()]);
    let r = row();
    let rows = [&r; 3];
    let before = weights(&agent);
    for bad in [
        &[0., 0., 0.][..],
        &[1.],
        &[1., 1., -1e-150],
        &[1., 1., f64::INFINITY],
        &[1., 1., f64::NAN],
        &[1., 1., f64::MAX],
        &[1., 1., f64::MIN_POSITIVE],
    ] {
        assert_eq!(agent.update_weighted(&rows, bad), Err(Error::SampleWeight));
        assert_eq!(
            agent.update_weighted_returns(&rows, &[1.; 3], bad),
            Err(Error::SampleWeight)
        );
    }
    let mut bad = row();
    bad.action = 0;
    assert!(
        agent
            .update_weighted(&[&r, &r, &bad], &[1., 1., 0.])
            .is_err()
    );
    assert!(
        agent
            .update_weighted_returns(&rows, &[0., 1., f64::NAN], &[1.; 3])
            .is_err()
    );
    assert_eq!(
        agent.update_weighted(&rows, &[1., 1., f64::from(f32::MAX)]),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(agent.updates(), 0);
    assert_eq!(weights(&agent), before);
    let valid = agent.update_weighted(&rows, &[1.; 3]).unwrap();
    assert_eq!(valid.errors, [-5.; 3]);
}

#[test]
fn commit_feedback_only_after_a_successful_optimizer_step() -> Result<(), Error> {
    let mut agent = learner();
    let mut trainer = PrioritizedTrainer::new(
        ReplayConfig {
            capacity: 2,
            warmup: 2,
            every: 1,
            updates: 1,
            batch_size: 16,
        },
        37,
    )
    .unwrap();
    let first = row();
    let mut second = row();
    second.next = Step::terminal(Discrete::new(Vec::new(), []), 6.);
    trainer.push(first, NonZeroU64::MIN);
    trainer.push(second, NonZeroU64::new(2).unwrap());
    let mut sampled = Vec::new();
    let failed = trainer.update(|draws, next| {
        sampled.extend(draws.iter().map(|x| x.index));
        next.fill(NonZeroU64::MAX);
        let rows: Vec<_> = draws.iter().map(|x| x.row).collect();
        agent.update_weighted(&rows, &[])
    });
    assert_eq!(failed, Err(Error::SampleWeight));
    assert_eq!(agent.updates(), 0);
    let report = trainer
        .update(|draws, next| {
            let rows: Vec<_> = draws.iter().map(|x| x.row).collect();
            let weights: Vec<_> = draws.iter().map(|x| x.uniform_weight).collect();
            assert_eq!(sampled, draws.iter().map(|x| x.index).collect::<Vec<_>>());
            let result = agent.update_weighted(&rows, &weights)?;
            for (target, delta) in next.iter_mut().zip(result.errors) {
                *target = NonZeroU64::new(1 + delta.abs() as u64).unwrap();
            }
            Ok::<_, Error>(result.update)
        })?
        .unwrap();
    assert_eq!(report.step, 1);
    assert_eq!(trainer.completed(), 1);
    assert_eq!(
        trainer.entries().map(|(_, p)| p.get()).collect::<Vec<_>>(),
        [6, 3]
    );
    Ok(())
}

#[test]
fn scheduled_rates_apply_once_to_all_return_and_feedback_paths() -> Result<(), Error> {
    let mut plain = learner();
    let mut weighted = learner();
    let a = row();
    let rows = [&a, &a];
    let initial = weights(&plain);
    for invalid in [0., -0.001, f64::NAN, f64::INFINITY] {
        assert_eq!(
            plain.at_rate(invalid).returns(&rows, &[7., 7.]),
            Err(Error::InvalidRate)
        );
        assert_eq!(
            weighted
                .at_rate(invalid)
                .weighted_bootstrap(&rows, &[1.; 2], RootRule::GREEDY),
            Err(Error::InvalidRate)
        );
    }
    assert_eq!(plain.updates(), 0);
    assert_eq!(weighted.updates(), 0);
    assert_eq!(initial, weights(&weighted));
    let a = plain.at_rate(0.001).bootstrap(&rows, RootRule::Argmax)?;
    let b = weighted
        .at_rate(0.001)
        .weighted_bootstrap(&rows, &[1.; 2], RootRule::Argmax)?;
    assert_eq!(a, b.update);
    assert_eq!(weights(&plain), weights(&weighted));
    assert!((initial[2] - weights(&plain)[2] - 0.001).abs() < 1e-6);
    let a = plain.at_rate(0.007).returns(&rows, &[3., 3.])?;
    let b = weighted
        .at_rate(0.007)
        .weighted_returns(&rows, &[3., 3.], &[1.; 2])?;
    assert!(a.synced);
    assert_eq!(a, b.update);
    assert_eq!(plain.config().learning_rate, 0.02);
    assert_eq!(weighted.config().learning_rate, 0.02);
    assert_eq!(
        plain.update(&rows)?,
        weighted.update_with_rate(&rows, 0.02)?
    );
    assert_eq!(weights(&plain), weights(&weighted));
    Ok(())
}

#[test]
fn retained_replay_recomputes_both_heads_across_target_syncs() -> Result<(), Error> {
    let a = row();
    let mut b = row();
    b.next = Step::terminal(Discrete::new(Vec::new(), []), 4.5);
    let mut c = row();
    c.action = 1;
    c.next.observation = Discrete::new(vec![-1.], [1, 2]);
    let rows = [&b, &a, &c, &b, &a];
    let labels = [3.5, 1., 0.5, 4.5, -8.];
    for mode in [Rule::Double, Rule::Dqn] {
        for parallel in [false, true] {
            let mut fresh = learner();
            let mut kept = learner();
            for agent in [&mut fresh, &mut kept] {
                agent.config.rule = mode;
                if parallel {
                    agent.set_replicas(&[device()]);
                }
            }
            let bootstrap = kept.prepare_with_rule(&rows, RootRule::Argmax)?;
            let complete = kept.prepare_returns(&rows, &labels)?;
            assert_eq!(bootstrap.rows(), rows.len());
            assert_eq!(complete.rows(), labels.len());
            for step in 1..=6 {
                let importance = [1., 0., 0.25 * step as f64, 0.1, 0.7];
                let rate = 0.02 / step as f64;
                match step {
                    1 | 3 | 6 => {
                        assert_eq!(fresh.update(&rows)?, kept.update_prepared(&bootstrap)?)
                    }
                    2 => assert_eq!(
                        fresh.at_rate(rate).weighted_bootstrap(
                            &rows,
                            &importance,
                            RootRule::Argmax
                        )?,
                        kept.at_rate(rate)
                            .weighted_prepared(&bootstrap, &importance)?
                    ),
                    4 => assert_eq!(
                        fresh.at_rate(rate).returns(&rows, &labels)?,
                        kept.at_rate(rate).prepared(&complete)?
                    ),
                    _ => assert_eq!(
                        fresh
                            .at_rate(rate)
                            .weighted_returns(&rows, &labels, &importance)?,
                        kept.at_rate(rate)
                            .weighted_prepared(&complete, &importance)?
                    ),
                }
                assert_eq!(fresh.updates(), step);
                assert_eq!(weights(&fresh), weights(&kept));
                assert_eq!(fresh.targets(&rows)?, kept.targets(&rows)?);
            }
        }
    }
    Ok(())
}

#[test]
fn validate_retained_layout_and_bootstrap_without_touching_adam() -> Result<(), Error> {
    let mut agent = learner();
    let mut fresh = learner();
    let a = row();
    let rows = [&a; 3];
    let values = [1., 2., 3.];
    let live = agent.prepare_with_rule(&rows, RootRule::GREEDY)?;
    let fixed = agent.prepare_returns(&rows, &values)?;
    let bad = |x: Result<Update, Error>| assert_eq!(x, Err(Error::Dimensions));
    agent.set_replicas(&[device()]);
    bad(agent.update_prepared(&live));
    bad(agent.update_prepared(&fixed));
    agent.set_replicas(&[]);
    agent.config.gamma = 0.;
    bad(agent.update_prepared(&live));
    agent.config.gamma = fresh.config.gamma;
    agent.config.rule = Rule::Dqn;
    bad(agent.update_prepared(&live));
    assert_eq!(agent.at_rate(0.).prepared(&fixed), Err(Error::InvalidRate));
    assert!(matches!(
        agent.prepare_returns(&rows, &[0.]),
        Err(Error::ValueTarget)
    ));
    assert!(matches!(
        agent.prepare_returns(&rows, &[f64::MAX; 3]),
        Err(Error::ValueTarget)
    ));
    assert_eq!(agent.updates(), 0);
    assert_eq!(
        agent.update_prepared(&fixed)?,
        fresh.update_returns(&rows, &values)?
    );
    assert_eq!(weights(&agent), weights(&fresh));
    Ok(())
}

#[test]
fn grouped_steps_keep_target_syncs_and_rollback_the_whole_schedule() -> Result<(), Error> {
    for parallel in [false, true] {
        let mut kept = learner();
        let mut fresh = learner();
        if parallel {
            kept.set_replicas(&[device()]);
            fresh.set_replicas(&[device()]);
        }
        let a = row();
        let mut terminal = row();
        terminal.next = Step::terminal(Discrete::new(Vec::new(), []), -0.75);
        let rows = [&a, &terminal, &a];
        let live = kept.prepare_with_rule(&rows, RootRule::Argmax)?;
        let fixed = kept.prepare_returns(&rows, &[5., -2., 0.75])?;
        // The input passes validation, but its product with a positive
        // online weight overflows. The first step crosses a sync boundary.
        let mut huge = row();
        huge.observation.state = vec![f32::MAX];
        let bad = kept.prepare_returns(&[&huge], &[0.])?;
        assert_eq!(kept.fit_prepared([]), Err(Error::EmptyBatch));
        assert_eq!(kept.update_prepared(&live)?, fresh.update(&rows)?);
        let before = weights(&kept);
        assert_eq!(
            kept.fit_prepared([&fixed, &live, &bad]),
            Err(Error::NonFiniteLoss)
        );
        assert_eq!(kept.updates(), 1);
        assert_eq!(weights(&kept), before);
        assert_eq!(kept.targets(&rows)?, fresh.targets(&rows)?);
        let schedule = [&fixed, &live, &live, &fixed, &live];
        let grouped = kept.fit_prepared(schedule)?;
        let expected = schedule
            .into_iter()
            .map(|batch| fresh.update_prepared(batch))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(grouped, expected);
        assert_eq!(kept.updates(), 6);
        assert_eq!(weights(&kept), weights(&fresh));
        assert_eq!(kept.targets(&rows)?, fresh.targets(&rows)?);
    }
    Ok(())
}

#[test]
fn a_full_step_counter_rejects_training_before_mutation() -> Result<(), Error> {
    let mut agent = learner();
    let a = row();
    let live = agent.prepare_with_rule(&[&a], RootRule::Argmax)?;
    agent.updates = u64::MAX - 1;
    let before = weights(&agent);
    assert_eq!(
        agent.fit_prepared([&live, &live]),
        Err(Error::InvalidInterval)
    );
    assert_eq!(weights(&agent), before);
    assert_eq!(agent.update_prepared(&live)?.step, u64::MAX);
    let before = weights(&agent);
    assert_eq!(agent.update(&[&a]), Err(Error::InvalidInterval));
    assert_eq!(weights(&agent), before);
    Ok(())
}

#[test]
fn one_step_refresh_obeys_the_decision_after_success_and_resumes_the_clock() -> Result<(), Error> {
    let mut agent = learner();
    let rows = [&row()];
    let config = agent.config();
    let initial = read(agent.target().weights.val()).unwrap();
    let batch = agent.prepare_returns(&rows, &[2.])?;
    let rate = config.learning_rate;
    let _abandoned = agent.at_rate(rate).with_target_sync(true);
    assert_eq!(
        agent.at_rate(0.).with_target_sync(true).prepared(&batch),
        Err(Error::InvalidRate)
    );
    assert_eq!(agent.updates(), 0);
    assert_eq!(read(agent.target().weights.val()).unwrap(), initial);
    let first = agent
        .at_rate(rate)
        .with_target_sync(true)
        .weighted_bootstrap(&rows, &[1.], RootRule::Argmax)?;
    assert_eq!(first.errors, [-5.]);
    assert!(first.update.synced);
    let frozen = weights(&agent);
    assert_ne!(initial, frozen);
    assert_eq!(read(agent.target().weights.val()).unwrap(), frozen);
    let second = agent
        .at_rate(rate)
        .with_target_sync(false)
        .prepared(&batch)?;
    assert_eq!(second.step, 2);
    assert!(!second.synced);
    assert_ne!(weights(&agent), frozen);
    assert_eq!(read(agent.target().weights.val()).unwrap(), frozen);
    assert!(!agent.update(&rows)?.synced);
    let fourth = agent.update_returns(&rows, &[7.])?;
    assert_eq!(fourth.step, 4);
    assert!(fourth.synced);
    assert_eq!(read(agent.target().weights.val()).unwrap(), weights(&agent));
    assert_eq!(agent.config(), config);
    Ok(())
}
