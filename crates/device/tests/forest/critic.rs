//! Read the original policy or a new one, then attach the same critic and replay transitions.

use super::*;
#[cfg(feature = "cuda")]
use arbolearn_device::cuda::{CudaDecisionBatch, CudaRootBatch};
use arbolearn_device::{DecisionBatch, TraceSteps};

#[cfg(feature = "cuda")]
pub(super) fn compare(snapshot: &CudaDecisionBatch, cpu: &DecisionBatch) -> Result<(), Error> {
    assert_eq!(snapshot.shape(), cpu.shape());
    let labels = snapshot.read()?;
    for (gpu, host) in [
        (labels.policy.as_slice(), &cpu.labels().policy),
        (labels.value.as_slice(), &cpu.labels().value),
    ] {
        assert_eq!(gpu.len(), host.len());
        for (&x, &y) in gpu.iter().zip(host) {
            assert!(
                x.is_finite() && (x - y).abs() <= 2e-12 * y.abs().max(f64::MIN_POSITIVE),
                "{x} vs {y}"
            );
        }
    }
    Ok(())
}

#[test]
fn improved_labels_survive_forced_moves_zero_visits_and_new_snapshots() -> Result<(), Error> {
    let model = table(false);
    let rows: Vec<_> = (0..133)
        .map(|i| {
            let mut r = Root::new(usize::from(i % 3 > 0));
            r.budget = Some([0, 1, 8][i % 3]);
            r
        })
        .collect();
    let critic = [-4., 8., 2., 1.].repeat(rows.len());
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            budget: 8,
            max_depth,
            ..Config::default()
        };
        let forest = model.search_forest(&rows, cfg, 2)?;
        let labels = forest.improved_decisions()?;
        let original = forest.columns();
        assert_eq!(original.improved, labels.labels().policy);
        assert_eq!(original.policy_value, labels.labels().value);
        assert_eq!(labels.shape(), (rows.len(), 4, 2));
        let borrowed = original.improved_decisions()?;
        assert_eq!(
            borrowed.labels().policy.as_ptr(),
            original.improved.as_ptr()
        );
        let paired = borrowed.with_critic(critic.clone(), None, 2)?;
        assert_eq!(
            borrowed.critic_values(&critic, None, 2)?,
            paired.labels().value
        );
        assert_eq!(paired.shape(), (rows.len(), 4, 1));
        for (&q, p) in paired
            .labels()
            .value
            .iter()
            .zip(original.improved.chunks_exact(original.actions))
        {
            assert_eq!(
                q,
                arbolearn::root::evaluate_policy(p, &critic[..4]).unwrap()
            );
        }
        assert_eq!(
            forest.into_columns().into_improved_decisions()?.labels(),
            labels.labels()
        );
        #[cfg(feature = "cuda")]
        {
            let gpu = model.cuda(0);
            let mut workspace = gpu.prepare(&rows, cfg)?;
            let fresh = workspace.run_decisions()?;
            let _ = workspace.run_columns()?;
            let retained = gpu.search_forest(&rows, cfg)?.improved_decisions()?;
            let q = CudaRootBatch::from_scores(4, &critic, None, None, 0)?;
            for batch in [fresh, retained] {
                compare(&batch, &labels)?;
                compare(&batch.with_critic(&q)?, &paired)?;
                let values = batch.critic_values(&q)?.read()?;
                for (x, y) in values.as_slice().iter().zip(&paired.labels().value) {
                    assert!((x - y).abs() < 1e-11);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn improved_policies_reject_non_decisions_and_corrupt_columns() -> Result<(), Error> {
    let model = table(true);
    for invalid in [1, 2] {
        let rows = [Root::new(0), Root::new(invalid)];
        let cfg = config();
        let forest = model.search_forest(&rows, cfg, 1)?;
        assert_eq!(
            forest.improved_decisions().unwrap_err(),
            Error::Root { row: 1 }
        );
        #[cfg(feature = "cuda")]
        assert!(matches!(
            model
                .cuda(0)
                .search_forest(&rows, cfg)?
                .improved_decisions(),
            Err(Error::Root { row: 1 })
        ));
    }
    let mut columns = model
        .search_forest(&[Root::new(0)], config(), 1)?
        .into_columns();
    columns.improved[1] = 0.75;
    assert_eq!(
        columns.improved_decisions().unwrap_err(),
        Error::Root { row: 0 }
    );
    columns.action.clear();
    assert_eq!(
        columns.into_improved_decisions().unwrap_err(),
        Error::Dimensions
    );
    Ok(())
}

#[test]
fn keep_policy_replace_support_and_replay_unvisited_actions() -> Result<(), Error> {
    let counts = [1, 3, 0, 0];
    let actor = [0., 0., f64::NAN, f64::NAN];
    let original_mask = [true, true, false, false];
    let critic = [8., -4., 10., f64::NAN];
    let mask = [true, true, true, false];
    let labels = DecisionBatch::from_owned_scores(
        4,
        actor.to_vec(),
        Some(&counts),
        Some(original_mask.to_vec()),
        Rule::Visits,
        1,
    )?;
    let snapshot = labels.with_critic(critic.to_vec(), Some(mask.to_vec()), 1)?;
    assert_eq!(snapshot.labels().value, [-1.]);
    assert_eq!(labels.labels().value, [0.]);
    assert_eq!(snapshot.labels().policy, labels.labels().policy);
    #[cfg(feature = "cuda")]
    let gpu = {
        let mut selector =
            CudaRootBatch::from_scores(4, &actor, Some(&counts), Some(&original_mask), 0)?;
        let fixed = selector.prepare(Rule::Visits)?;
        let reviewer =
            CudaRootBatch::from_owned_pair(4, vec![0.; 4], critic.to_vec(), None, Some(&mask), 0)?;
        let updated = fixed.with_critic(&reviewer)?;
        compare(&updated, &snapshot)?;
        compare(&fixed, &labels)?;
        updated
    };
    for (slot, behavior, expected) in [
        (1, None, 6.),
        (1, Some(&[0.5][..]), 8.),
        (2, None, 0.),
        (-1, None, 0.),
        (3, None, 0.),
    ] {
        let path = TraceSteps {
            lanes: 1,
            rewards: &[1., 4.],
            discounts: &[1., 0.],
            successors: Some(&[0, 0]),
            next_actions: &[slot],
            behavior,
        };
        if slot == 3 {
            assert!(matches!(
                snapshot.action_returns(path, 1., 1., 2),
                Err(Error::Transition { row: 0 })
            ));
            #[cfg(feature = "cuda")]
            assert!(matches!(
                gpu.read_action_returns(path, 1., 1.),
                Err(Error::Transition { row: 0 })
            ));
        } else {
            assert_eq!(snapshot.action_returns(path, 1., 1., 2)?, [expected, 4.]);
            #[cfg(feature = "cuda")]
            assert_eq!(
                gpu.read_action_returns(path, 1., 1.)?.as_slice(),
                [expected, 4.]
            );
        }
    }
    Ok(())
}

#[test]
fn positive_mass_requires_a_critic_but_zero_mass_can_use_masked_padding() -> Result<(), Error> {
    let labels = arbolearn_device::VectorTargets {
        actions: 2,
        players: 1,
        policy: vec![1., 0., 0., 1.],
        value: vec![1., 2.],
    };
    let fixed = labels.decisions()?;
    let mask = [true, false, true, false];
    let q = [2., 10., 3., 9.];
    assert_eq!(
        fixed
            .with_critic(q.to_vec(), Some(mask.to_vec()), 1)
            .unwrap_err(),
        Error::Root { row: 1 }
    );
    assert_eq!(
        fixed.with_critic(q.to_vec(), None, 0).unwrap_err(),
        Error::Config
    );
    assert_eq!(
        fixed.with_critic(vec![0.; 2], None, 1).unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        fixed
            .with_critic(vec![0.; 4], Some(vec![true; 2]), 1)
            .unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        fixed
            .with_critic(vec![1., f64::NAN, 1., 1.], None, 1)
            .unwrap_err(),
        Error::Numerical { row: 0 }
    );
    #[cfg(feature = "cuda")]
    {
        let mut actor = CudaRootBatch::from_scores(2, &labels.policy, None, None, 0)?;
        let pi = actor.prepare(Rule::Argmax)?;
        let unsupported = CudaRootBatch::from_scores(2, &q, None, Some(&mask), 0)?;
        assert!(matches!(
            pi.with_critic(&unsupported),
            Err(Error::Root { row: 1 })
        ));
        let wrong = CudaRootBatch::from_scores(4, &q, None, None, 0)?;
        assert!(matches!(
            pi.critic_values(&unsupported)?.read(),
            Err(Error::Root { row: 1 })
        ));
        assert!(matches!(pi.critic_values(&wrong), Err(Error::Dimensions)));
        assert!(matches!(pi.with_critic(&wrong), Err(Error::Dimensions)));
        if arbolearn_device::cuda::device_count() > 1 {
            let remote = CudaRootBatch::from_scores(2, &q, None, None, 1)?;
            assert!(matches!(pi.with_critic(&remote), Err(Error::Device(_))));
        }
        let valid = CudaRootBatch::from_scores(2, &q, None, None, 0)?;
        compare(
            &pi.with_critic(&valid)?,
            &fixed.with_critic(q.to_vec(), None, 1)?,
        )?;
    }
    Ok(())
}

#[test]
fn a_wide_critic_scales_only_slots_with_positive_probability() -> Result<(), Error> {
    let rows = 521;
    let width = 131;
    let n = rows * width;
    let mut counts = vec![0; n];
    let mut q = vec![f64::MAX; n];
    let tiny = f64::from_bits(2);
    let cases = [
        ([tiny, 2. * tiny], 1.5 * tiny),
        ([f64::MAX, f64::MAX], f64::MAX),
        ([f64::MAX, -f64::MAX], 0.),
        ([-4., 6.], 1.),
    ];
    let scores = vec![0.; n];
    for i in 0..rows {
        let [x, y] = cases[i % cases.len()].0;
        let first = i * width;
        counts[first + 1] = 1;
        counts[first + width - 1] = 1;
        q[first + 1] = x;
        q[first + width - 1] = y;
    }
    let original = DecisionBatch::from_owned_scores(
        width,
        scores.clone(),
        Some(&counts),
        None,
        Rule::Visits,
        4,
    )?;
    let host = original.with_critic(q.clone(), None, 4)?;
    for (i, &x) in host.labels().value.iter().enumerate() {
        assert_eq!(x, cases[i % cases.len()].1);
    }
    #[cfg(feature = "cuda")]
    {
        let mut selector = CudaRootBatch::from_owned_scores(width, scores, Some(counts), None, 0)?;
        let saved = selector.prepare(Rule::Visits)?;
        let reviewer = CudaRootBatch::from_owned_scores(width, q, None, None, 0)?;
        let actual = saved.with_critic(&reviewer)?.read()?;
        assert_eq!(actual.value.as_slice(), host.labels().value);
    }
    Ok(())
}

#[test]
fn a_dense_critic_handles_rounded_mass_and_cancellation() -> Result<(), Error> {
    // 1/68 does not add up to exactly one with either scalar or warp sums.
    // Each pair has the same probability. Three of the rows require care
    // with the scale or the conditioning of the expectation.
    let width = 68;
    let tiny = f64::from_bits(2);
    let cases = [
        ([-2., 8.], 3.),
        ([-4., 4.], 0.),
        ([tiny, tiny * 2.], tiny * 1.5),
        ([f64::MAX, f64::MAX * 0.5], f64::MAX * 0.75),
    ];
    let q: Vec<_> = cases
        .iter()
        .flat_map(|(pair, _)| pair.repeat(width / 2))
        .collect();
    let check = |values: &[f64]| {
        assert_eq!(values.len(), cases.len());
        for (&y, (_, x)) in values.iter().zip(cases) {
            assert!(
                y.is_finite() && (y - x).abs() <= x.abs() * 2e-12,
                "{y} vs {x}"
            );
        }
    };
    let input = vec![0.; q.len()];
    let fixed =
        DecisionBatch::from_owned_scores(width, input.clone(), None, None, Rule::GREEDY, 1)?;
    check(&fixed.with_critic(q.clone(), None, 1)?.labels().value);
    #[cfg(feature = "cuda")]
    {
        let mut selector = CudaRootBatch::from_owned_scores(width, input, None, None, 0)?;
        let saved = selector.prepare(Rule::GREEDY)?;
        let critic = CudaRootBatch::from_owned_scores(width, q, None, None, 0)?;
        let pending = saved.critic_values(&critic)?;
        check(saved.with_critic(&critic)?.read()?.value.as_slice());
        drop(critic);
        drop(saved);
        check(pending.read()?.as_slice());
    }
    Ok(())
}

#[test]
fn revaluations_share_policy_and_release_unused_critics_independently() -> Result<(), Error> {
    use std::sync::Arc;
    let original = DecisionBatch::from_owned_scores(2, vec![2., 6.], None, None, Rule::Visits, 1)?;
    let p = original.labels().policy.as_ptr();
    let v = original.labels().value.as_ptr();
    let original = original.into_shared();
    assert_eq!(original.labels().value.as_ref().as_ptr(), v);
    let q = Arc::new(vec![8., -4.]);
    let other = original.revalue(q.clone(), None, 1)?;
    let latest = other.revalue(Arc::new(vec![9., 1.]), None, 2)?;
    assert_eq!(Arc::strong_count(&q), 2);
    for (snapshot, expected) in [(&original, 4.), (&other, 2.), (&latest, 5.)] {
        assert_eq!(snapshot.labels().policy.as_ref().as_ptr(), p);
        assert_eq!(snapshot.labels().value.as_ref(), [expected]);
    }
    assert!(matches!(
        latest.revalue(q.clone(), Some(Arc::new(vec![false, true])), 1),
        Err(Error::Root { row: 0 })
    ));
    let steps = TraceSteps {
        lanes: 1,
        rewards: &[1., 4.],
        discounts: &[1., 0.],
        successors: Some(&[0, 0]),
        next_actions: &[1],
        behavior: None,
    };
    let record = original.record_actions(steps)?;
    let read = |label: &DecisionBatch<arbolearn_device::SharedColumn>| {
        label.action_returns(record.as_steps(), 1., 1., 2)
    };
    assert_eq!(read(&original)?, [4., 4.]);
    assert_eq!(read(&other)?, [7., 4.]);
    drop(original);
    drop(other);
    assert_eq!(Arc::strong_count(&q), 1);
    assert_eq!(read(&latest)?, [7.5, 4.]);
    let labels = latest.into_labels();
    let recovered = labels.policy.into_vec();
    assert_eq!(recovered.as_ptr(), p);
    Ok(())
}
