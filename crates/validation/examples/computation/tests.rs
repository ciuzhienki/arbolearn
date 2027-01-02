use super::*;

#[test]
fn no_mutation_or_hidden_probes_without_credit() {
    let lake = FrozenLake::dry();
    let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
    let bill = study.bill.clone();
    assert_eq!(study.schedule(&lake, Schedule::Adaptive, 1).unwrap(), 1);
    assert_eq!(study.bill, bill);
    assert_eq!(study.selected, study.learner);
}

#[test]
fn snapshots_and_repeated_visits_pay_for_distinct_successors() {
    let lake = FrozenLake::default();
    let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(10)).unwrap();
    let job = Job {
        stage: Stage::Plan,
        sweeps: 2,
    };
    assert_eq!(study.fit.outcome_count(), study.rows);
    let first = study.quote(job, 1);
    study.work(&lake, job, 1).unwrap();
    assert_eq!(study.bill.outcomes, 3 * study.rows as u64);
    assert_eq!(first - study.quote(job, 1), study.rows as u64);
    study.collect().unwrap();
    assert!(study.model.is_none());
    assert!(study.fit.outcome_count() > study.rows);
    let estimate = study.quote(job, 1);
    let before = study.bill.cost();
    study.work(&lake, job, 1).unwrap();
    assert!(study.bill.cost() - before <= estimate);
}

#[test]
fn nested_sweeps_include_data_and_snapshot_costs() {
    let lake = FrozenLake::default();
    let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
    let job = Job {
        stage: Stage::Replan,
        sweeps: 3,
    };
    let before = study.bill.clone();
    let cap = study.quote(job, 6);
    study.work(&lake, job, 6).unwrap();
    assert_eq!(study.bill.real - before.real, study.rows as u64);
    assert_eq!(study.bill.updates - before.updates, 4 * study.rows as u64);
    assert_eq!(study.bill.outcomes, 4 * study.fit.outcome_count() as u64);
    assert!(study.bill.cost() - before.cost() <= cap);
}

#[test]
fn unchanged_performance_does_not_inherit_an_old_loss() {
    let lake = FrozenLake::dry();
    let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
    for _ in 0..16 {
        study.plan().unwrap();
    }
    study.selected = study.learner.clone();
    study.learner = Table::default();
    let old = study.learner.clone();
    // The greedy default stays at the start. This decision is unreachable.
    study.learner.set(14, 2, 1.).unwrap();
    assert_ne!(
        common::actions(&study.views, &old).unwrap(),
        common::actions(&study.views, &study.learner).unwrap()
    );
    let (marginal, relative) = study.review(&lake, &old).unwrap();
    assert_eq!(marginal, 0.);
    assert!(relative < 0.);
}

#[test]
fn account_for_review_savings_and_repeat_the_schedule() {
    for strategy in [
        Schedule::Adaptive,
        Schedule::Cyclic,
        Schedule::Replay,
        Schedule::Model,
    ] {
        let run = compare(&CliffWalking::slippery(), strategy, 1).unwrap();
        assert_eq!(run.bill.cost() + run.unspent, BUDGET);
        assert!(run.confirm_steps <= run.confirmation * HORIZON);
        assert!(run.confirmation <= 2 * PAIRS);
        assert!(run.bill.reviews < run.bill.decisions * SCREEN);
        if strategy == Schedule::Adaptive {
            assert_eq!(
                run,
                compare(&CliffWalking::slippery(), strategy, 1).unwrap()
            );
        } else {
            assert_eq!(run.bill.scans, run.bill.decisions);
        }
    }
}

#[test]
fn a_larger_fitted_model_reduces_the_number_of_planning_sweeps() {
    let lake = FrozenLake::default();
    let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
    let plan = Job {
        stage: Stage::Plan,
        sweeps: 1,
    };
    let before = study.size(plan, Schedule::Balanced);
    for _ in 0..16 {
        study.collect().unwrap();
    }
    let now = study.size(plan, Schedule::Balanced);
    assert!(now.sweeps < before.sweeps);
    assert_eq!(now, study.size(plan, Schedule::FixedBalanced));
    assert_eq!(now, study.size(plan, Schedule::ZeroGain));
    assert!(study.quote(now, 3) <= 2 * SCREEN + 2 * study.rows as u64 + 3);
}

#[test]
fn zero_gain_masks_only_the_feedback_to_the_root() {
    assert_eq!(Schedule::Balanced.feedback(0.75, -0.25), 0.75);
    assert_eq!(Schedule::Relative.feedback(0.75, -0.25), -0.25);
    assert_eq!(Schedule::ZeroGain.feedback(0.75, -0.25), 0.);
    assert_eq!(Schedule::ZeroGain.feedback(-0.25, 0.75), 0.);

    // Both roots must choose the same first action, pay for the same review, and keep the same improvement.
    let task = FrozenLake::dry();
    let run = |rule| {
        let mut study = Study::new(task.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
        let fallback = study.selected.clone();
        let budget = 2 * SCREEN + 2 * study.rows as u64 + 3;
        let before = study.bill.cost();
        let left = study.schedule(&task, rule, budget).unwrap();
        assert_eq!(study.bill.cost() - before + left, budget);
        assert_eq!(study.bill.decisions, 1);
        assert_eq!(study.bill.scans, 3);
        assert!(study.bill.reviews > 0);
        assert_ne!(study.selected, fallback);
        (study.bill, study.selected, study.learner, left)
    };
    assert_eq!(run(Schedule::Balanced), run(Schedule::ZeroGain));
}

#[test]
fn sharing_preserves_reviews_until_a_rejection_breaks_the_match() {
    let lake = FrozenLake::dry();
    let make = || Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
    let mut full = make();
    let mut shared = make();
    shared.reuse = true;
    let plan = Job {
        stage: Stage::Plan,
        sweeps: 16,
    };
    for study in [&mut full, &mut shared] {
        assert!(study.work(&lake, plan, 3).unwrap().1 > 0.);
        let bill = study.bill.clone();
        assert_eq!(study.work(&lake, plan, 3).unwrap(), (0., 0.));
        assert_eq!(study.bill.reviews, bill.reviews);
        assert_eq!(study.bill.saved, bill.saved);
        assert!(study.selected_current);
        let old = study.learner.clone();
        study.learner = Table::default();
        assert!(study.review(&lake, &old).unwrap().1 < 0.);
        assert!(!study.selected_current);
        let saved = study.bill.saved;
        let old = study.learner.clone();
        study.learner.set(14, 2, 1.).unwrap();
        let (marginal, relative) = study.review(&lake, &old).unwrap();
        assert_eq!(marginal, 0.);
        assert!(relative < 0.);
        assert_eq!(study.bill.saved, saved);
    }
    assert!(shared.bill.saved > 0);
    assert_eq!(full.bill.reviews, shared.bill.reviews + shared.bill.saved);
    assert_eq!(full.selected, shared.selected);
    assert_eq!(full.validate, shared.validate);
}

#[test]
fn reuse_changes_only_the_actual_charge_on_the_first_stochastic_job() {
    let lake = FrozenLake::default();
    let run = |rule| {
        let mut study = Study::new(lake.dynamics().unwrap(), &mut Rng::new(9)).unwrap();
        let budget = 2 * SCREEN + 2 * study.rows as u64 + 3;
        let left = study.schedule(&lake, rule, budget).unwrap();
        assert_eq!(study.bill.decisions, 1);
        let saved = study.bill.saved;
        study.bill.reviews += saved;
        study.bill.saved = 0;
        (study.bill, study.selected, study.learner, left - saved)
    };
    assert_eq!(run(Schedule::Balanced), run(Schedule::Reuse));
    assert_eq!(run(Schedule::FixedBalanced), run(Schedule::FixedReuse));
}

#[test]
fn short_jobs_can_leave_the_gate_with_only_the_initial_fallback() {
    for seed in [20_043, 20_050] {
        let task = CliffWalking::slippery();
        let short = compare(&task, Schedule::Adaptive, seed).unwrap();
        let longer = compare(&task, Schedule::Balanced, seed).unwrap();
        assert!(!short.promoted && longer.promoted, "{seed}");
        assert!(short.bill.reviews > longer.bill.reviews, "{seed}");
        assert!(short.bill.real < longer.bill.real, "{seed}");
        assert!(short.reward < longer.reward, "{seed}");
    }
}

#[test]
fn sharing_a_prefix_preserves_both_labels_and_the_review_credit() -> Result<()> {
    // Both policies start right. At tile 1 the learner turns away from a hole.
    for task in [FrozenLake::dry(), FrozenLake::default()] {
        for reuse in [false, true] {
            let mut study = Study::new(task.dynamics()?, &mut Rng::new(91))?;
            study.reuse = reuse;
            study.selected = Table::default();
            study.selected.set(0, 2, 1.)?;
            study.selected.set(1, 1, 1.)?;
            let old = study.selected.clone();
            study.learner = old.clone();
            for (state, action) in [(1, 2), (2, 1), (6, 1), (10, 1), (14, 2)] {
                study.learner.set(state, action, 2.)?;
            }
            let mut next = study.validate.clone();
            let mut gain = 0.;
            let mut charged = 0;
            let mut saved = 0;
            let mut split = false;
            for start in EpisodeStart::sequence(next.next_u64()).take(PROBES) {
                let a = rollout(&task, &old, &start)?;
                let b = rollout(&task, &study.learner, &start)?;
                let pair = common::paired(&task, &old, &study.learner, &start)?;
                assert_eq!(pair.episodes, [a, b]);
                split |= pair.common_steps > 0 && pair.common_steps < a.steps.min(b.steps);
                gain += score(&task, &b) - score(&task, &a);
                charged += a.steps + b.steps;
                if reuse {
                    saved += a.steps;
                } else {
                    charged += a.steps;
                }
            }
            assert!(split);
            let gain = gain / PROBES as f64;
            assert_eq!(study.review(&task, &old)?, (gain, gain));
            assert_eq!(study.validate, next);
            assert_eq!(study.bill.reviews, charged as u64);
            assert_eq!(study.bill.saved, saved as u64);
            assert_eq!(study.selected, if gain > 0. { study.learner } else { old });
        }
    }
    Ok(())
}
