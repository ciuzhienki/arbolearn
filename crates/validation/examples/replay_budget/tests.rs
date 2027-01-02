use super::*;
use arbolearn::rl::Step;
use arbolearn_envs::FrozenLake;

#[test]
fn matched_schedules_pay_for_the_same_number_of_learner_calls() -> Result<()> {
    let model = FrozenLake::dry().model()?;
    for (panel, jobs, last, hand, hand_last) in [
        (ALIGNED, 512, 4096, 497, 4096),
        (PARTIAL, 520, 4225, 513, 4224),
    ] {
        for rule in SCHEDULES {
            let (a, time) = run(&model, panel, Collection::Coverage, rule, 1)?;
            let expected = if rule == Schedule::Hand { hand } else { jobs };
            assert_eq!(a.updates, expected);
            assert_eq!(a.draws, expected * MAX_BATCH);
            assert_eq!(a.rows, panel.rows);
            assert!(time.drain <= time.train);
            assert!(a.distinct > 0 && a.distinct <= a.rows);
            if rule == Schedule::Deferred {
                assert_eq!(a.first, CAPACITY);
                assert_eq!(a.last, panel.rows);
                assert_eq!(a.drains, panel.rows.div_ceil(CAPACITY));
            } else {
                assert_eq!(a.first, panel.config(rule)?.warmup);
                assert_eq!(
                    a.last,
                    if rule == Schedule::Hand {
                        hand_last
                    } else {
                        last
                    }
                );
                assert_eq!(a.tail_draws, 0);
            }
        }
    }
    Ok(())
}

#[test]
fn deferred_credit_can_sample_a_row_that_never_triggered_work() -> Result<()> {
    let mut trainer = ReplayTrainer::new(
        ReplayConfig {
            capacity: 1,
            warmup: 1,
            every: 4,
            updates: 1,
            batch_size: 1,
        },
        1,
    )?;
    let mut audit = Audit::default();
    for index in 0..3 {
        trainer.push(Transition {
            observation: Obs::new(0, [0]),
            action: 0,
            info: index,
            next: Step::terminal(Obs::new(1, []), index as f64),
        });
        audit.rows += 1;
    }
    assert_eq!(trainer.pending(), 1);
    let mut table = Table::default();
    let mut drawn = [false; 3];
    audit.drain(
        &mut trainer,
        &mut table,
        &mut drawn,
        1,
        &mut FixedRate(RATE),
    )?;
    assert_eq!(audit.tail_draws, 1);
    assert_eq!(drawn, [false, false, true]);
    assert_eq!(table.value(&0, &0), 0.4);
    Ok(())
}

#[test]
fn coverage_is_independent_of_the_learner_and_visits_every_legal_pair() -> Result<()> {
    for (_, task) in tasks::models()? {
        let mut a = tasks::Source::new(&task, Collection::Coverage, 23)?;
        let mut b = tasks::Source::new(&task, Collection::Coverage, 23)?;
        let zero = Table::default();
        let mut different = Table::default();
        let mut expected = std::collections::HashSet::new();
        for s in 0..task.states() {
            for &action in task.legal(s).unwrap() {
                different.set(s, action, action as f64)?;
                expected.insert((s, action));
            }
        }
        for sweep in 0..3 {
            let mut seen = std::collections::HashSet::new();
            for offset in 0..expected.len() {
                let index = sweep * expected.len() + offset;
                let row = a.next(&zero, index)?;
                assert_eq!(row, b.next(&different, index)?);
                assert!(seen.insert((row.observation.state, row.action)));
            }
            assert_eq!(seen, expected);
        }
    }
    Ok(())
}

#[test]
fn repeated_online_run_reproduces_both_policy_scores_and_draws() -> Result<()> {
    let task = FrozenLake::default().model()?;
    let repeat = || run(&task, PARTIAL, Collection::Online, Schedule::Budget, 22);
    let (a, _) = repeat()?;
    assert_eq!(a, repeat()?.0);
    assert!((0.0..=1.0).contains(&a.half_return));
    assert!((0.0..=1.0).contains(&a.final_return));
    Ok(())
}

#[test]
fn test_reward_is_undiscounted_even_after_several_moves() -> Result<()> {
    let task = FrozenLake::dry().model()?;
    let mut table = Table::default();
    assert_eq!(tasks::score(&task, &table)?.0, 0.);
    for (s, a) in [(0, 2), (1, 2), (2, 1), (6, 1), (10, 1), (14, 2)] {
        table.set(s, a, 1.)?;
    }
    let (value, policy) = tasks::score(&task, &table)?;
    assert_eq!(value, 1.);
    assert_eq!(tasks::encode(&policy)?, "22100x1x001xx02x");
    Ok(())
}

#[test]
fn pacing_shortens_the_first_wait_and_keeps_the_same_work_as_holding() -> Result<()> {
    let model = FrozenLake::dry().model()?;
    for panel in CHECKS {
        let grouped = panel.config(Schedule::Budget)?;
        let paced = panel.config(Schedule::Paced)?;
        assert!(paced.warmup < grouped.warmup);
        assert!(paced.warmup >= paced.batch_size);
        assert_eq!(grouped.batch_size, paced.batch_size);
        let run = |rule| run(&model, panel, Collection::Coverage, rule, 1729).map(|x| x.0);
        let a = run(Schedule::Paced)?;
        let b = run(Schedule::Held)?;
        assert_eq!((a.updates, a.draws), (b.updates, b.draws));
        assert_eq!(a.first, paced.warmup);
        assert_eq!(b.first, grouped.every);
        assert!(a.draws <= panel.draws && a.draws > panel.draws / 4);
        assert_eq!(a.reward_sum, b.reward_sum);
    }
    Ok(())
}

#[test]
fn fixed_control_matches_the_final_trigger_or_reports_incompatible_work() -> Result<()> {
    assert_eq!(ALIGNED.config(Schedule::Frequent)?.warmup, 8);
    assert_eq!(PARTIAL.config(Schedule::Frequent)?.warmup, 73);
    for panel in CHECKS.into_iter().skip(2) {
        assert!(panel.config(Schedule::Frequent).is_err());
    }
    Ok(())
}
