use super::*;

fn equal_state(a: &Dqn<Mlp>, b: &Dqn<Mlp>) -> Result<()> {
    assert_eq!(a.updates(), b.updates());
    assert_eq!(a.model().export()?, b.model().export()?);
    assert_eq!(a.target().export()?, b.target().export()?);
    Ok(())
}

#[test]
fn resume_matches_offline_weights_and_the_next_optimizer_steps() -> Result<()> {
    let device = device()?;
    let mut plain = learner(&device, 11)?;
    let batch = replay(&plain)?;
    let mut agent = learner(&device, 11)?;
    let mut history = History::default();
    let mut saved = Vec::new();
    // Exercise empty, pre-read, post-read, target-copy, and complete checkpoints.
    for stop in [0, 31, 32, 53, 56, 57, 96] {
        for step in usize::try_from(plain.updates())? + 1..=stop {
            let report = plain.update_prepared(&batch)?;
            assert_eq!(report.synced, step % 7 == 0);
            if step >= 32 && step % 8 == 0 {
                saved.push(plain.model().export()?);
            }
        }
        let fresh = replay(&agent)?;
        history.advance(&mut agent, &fresh, stop)?;
        assert_eq!(history.count, saved.len());
        equal_state(&agent, &plain)?;
        (agent, history) = Paused::save(agent, history)?.resume(&device)?;
        equal_state(&agent, &plain)?;
    }
    assert_eq!(saved.len(), 9);
    let mut offline = saved[0].clone();
    for (i, x) in offline.data.iter_mut().enumerate() {
        *x = saved.iter().map(|w| w.data[i]).sum::<f64>() / 9.;
    }
    assert_eq!(history.finish()?, offline);
    assert_ne!(plain.model().export()?, offline);
    let model = Mlp::from_weights(&offline, &device)?;
    let mut oracle = Dqn::new(model, &device, plain.config())?.policy(EpsilonGreedy::GREEDY);
    let views = states();
    let expected = oracle.values(&views.each_ref())?;
    let mut deployed = run(&device, false)?;
    assert_eq!(deployed.values(&views.each_ref())?, expected);
    for view in &views {
        use arbolearn::rl::Policy as _;
        assert_eq!(
            deployed.act(view, &mut Rng::new(7))?,
            oracle.act(view, &mut Rng::new(7))?
        );
    }
    assert!(expected.iter().all(|row| row.len() == 2 && row[0] > row[1]));
    let last = plain
        .policy(EpsilonGreedy::GREEDY)
        .values(&views.each_ref())?;
    assert_eq!(run(&device, true)?.values(&views.each_ref())?, last);
    assert_ne!(expected, last);
    // A missing Adam history would change the next update. Continue past a target refresh.
    let fresh = replay(&agent)?;
    for _ in 0..8 {
        assert_eq!(
            agent.update_prepared(&fresh)?,
            plain.update_prepared(&batch)?
        );
        equal_state(&agent, &plain)?;
    }
    Ok(())
}

#[test]
fn reject_missing_history_and_invalid_stops() -> Result<()> {
    let mut agent = learner(&device()?, 11)?;
    let batch = replay(&agent)?;
    let mut history = History::default();
    assert!(history.advance(&mut agent, &batch, TOTAL + 1).is_err());
    history.advance(&mut agent, &batch, 32)?;
    assert!(history.advance(&mut agent, &batch, 31).is_err());
    history.advance(&mut agent, &batch, 32)?;
    assert_eq!(history.count, 1);
    assert!(history.finish().is_err());
    let mut forged = agent.model().export()?;
    forged.data[0] = f64::INFINITY;
    assert!(
        History {
            count: 9,
            sum: Some(forged)
        }
        .finish()
        .is_err()
    );
    assert!(Paused::save(agent, History::default()).is_err());
    Ok(())
}

#[test]
fn a_larger_illegal_value_cannot_change_the_target_or_move() -> Result<()> {
    use arbolearn::rl::Policy as _;
    let d = device()?;
    // Constant outputs of -0.25, 8, and 1. The second state excludes slot 1.
    let weights = MlpWeights {
        inputs: 2,
        hidden: 1,
        outputs: 3,
        data: vec![0., 0., 0., 0., 0., 0., -0.25, 8., 1.],
    };
    let model = Mlp::from_weights(&weights, &d)?;
    let agent = Dqn::new(
        model,
        &d,
        DqnConfig {
            gamma: 0.9,
            ..DqnConfig::default()
        },
    )?;
    let [start, later] = states();
    let row = Transition {
        observation: start,
        action: 1,
        next: Step::new(later, 0.),
        info: (),
    };
    assert_eq!(agent.targets(&[&row])?, [0.9]);
    let mut policy = agent.policy(EpsilonGreedy::GREEDY);
    let view = &row.next.observation;
    assert_eq!(policy.values(&[view])?, [vec![1., -0.25]]);
    assert_eq!(policy.act(view, &mut Rng::new(7))?.action, 2);
    Ok(())
}

#[cfg(feature = "cpu-fast")]
#[test]
fn matching_tail_schedule() -> Result<()> {
    use arbolearn_burn::planning::TailAverage;
    assert!(TailAverage::new(9, 8)?.steps(TOTAL)?.eq(READS));
    Ok(())
}

// Reverse the order in alternate blocks and retain eight warmup pairs. Keep data preparation, pauses, and checks outside the measured interval.
#[test]
#[ignore = "paired CPU timings of training and policy deployment"]
fn timed_training() -> Result<()> {
    use std::time::Instant;
    let d = device()?;
    let views = states();
    let observations = views.each_ref();
    if cfg!(debug_assertions) {
        return Err("time this example in the release profile".into());
    }
    let expected = [
        run(&d, true)?.values(&observations)?,
        run(&d, false)?.values(&observations)?,
    ];
    for pair in 0..72 {
        let first_mode = (pair + pair / 2) % 2;
        let mut reference = None;
        for mode in [first_mode, 1 - first_mode] {
            let mut agent = learner(&d, 11)?;
            let batch = replay(&agent)?;
            let start = Instant::now();
            let mean = if mode == 0 {
                train(&mut agent, &batch, TOTAL)?;
                None
            } else {
                let mut history = History::default();
                history.advance(&mut agent, &batch, TOTAL)?;
                Some(history.finish()?)
            };
            let trained = Instant::now();
            let policy = if let Some(weights) = mean {
                from_mean(&d, weights)?
            } else {
                agent.policy(EpsilonGreedy::GREEDY)
            };
            let built = Instant::now();
            let q = policy.values(&observations)?;
            let first = Instant::now();
            for _ in 0..64 {
                std::hint::black_box(policy.values(&observations)?);
            }
            let done = Instant::now();
            assert_eq!(q, expected[mode]);
            let weights = agent.model().export()?;
            if let Some(first) = &reference {
                assert_eq!(first, &weights);
            } else {
                reference = Some(weights);
            }
            println!(
                "pair\t{}\t{mode}\t{}\t{}\t{}\t{}",
                pair,
                (trained - start).as_nanos(),
                (built - trained).as_nanos(),
                (first - built).as_nanos(),
                (done - first).as_nanos()
            );
        }
    }
    Ok(())
}
