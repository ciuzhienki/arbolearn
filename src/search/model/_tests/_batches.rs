//! Batch ownership, late recurrent replies, and backup order.

use super::*;

fn transition(handle: u32) -> Transition<u32, u8, Score> {
    Transition {
        reward: score(f64::from(handle) * 0.25),
        discount: 0.75,
        child: Prediction::Chance {
            handle,
            value: score(-0.5),
            outcomes: vec![(1, 0.5), (2, 0.5)],
        },
    }
}

#[test]
fn only_a_successful_batch_transfers_handles_rewards_and_visits() {
    let mut search = ModelSearch::new_ordered(&root(), Config::default()).unwrap();
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(2)
        })
        .unwrap();
    let mut work = Vec::new();
    search.step(2, &mut work);
    assert_eq!(work.len(), 2);
    let [a, b] = [work[1].token, work[0].token];
    let x = transition(2);
    let y = transition(3);
    let mut invalid = y.clone();
    invalid.discount = f64::NAN;
    let mut overflow = y.clone();
    overflow.reward = score(f64::MAX);
    if let Prediction::Chance { value, .. } = &mut overflow.child {
        *value = score(f64::MAX);
    }
    let mut repeated = y.clone();
    if let Prediction::Chance { outcomes, .. } = &mut repeated.child {
        outcomes[0].0 = outcomes[1].0;
    }
    let handles = search.handles.clone();
    let rewards = search.core.store.stats.reward.clone();
    let before = search.outcome().actions();
    search.resolve_batch(&[]).unwrap();
    for (token, result, error) in [
        (b, &invalid, Error::InvalidDiscount),
        (b, &overflow, Error::NonFiniteValue),
        (b, &repeated, Error::DuplicateAction),
        (a, &invalid, Error::UnknownToken),
    ] {
        assert_eq!(
            search.resolve_batch(&[(a, &x), (token, result)]),
            Err(BatchError { index: 1, error })
        );
        assert_eq!(search.pending_requests(), 2);
        assert_eq!(search.handles, handles);
        assert_eq!(search.core.store.stats.reward, rewards);
        assert_eq!(search.outcome().actions(), before);
        assert!(search.take_released().is_empty());
    }
    search.resolve_batch(&[(a, &x), (b, &y)]).unwrap();
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    assert!(search.drained());
    for (request, result) in work.iter().zip([y, x]) {
        let action = search
            .outcome()
            .actions()
            .into_iter()
            .find(|a| a.action == request.state.action)
            .unwrap();
        assert_eq!(action.visits, 1);
        assert_eq!(action.value, Some(score(result.reward.0[0] - 0.375)));
    }
    search.advance(work[1].state.action).unwrap();
    assert_eq!(search.root_handle(), Some(&2));
    let mut released = search.take_released();
    released.sort_unstable();
    assert_eq!(released, vec![3, 100]);
    assert_eq!(search.into_handles(), vec![2]);
}

#[test]
fn pending_root_releases_its_old_parent_once_after_a_corrected_reply() {
    let mut search = ModelSearch::new(&root(), Config::default()).unwrap();
    search.advance(0).unwrap();
    search.begin(Spec::halving(8)).unwrap();
    let mut work = Vec::new();
    search.step(1, &mut work);
    let token = work.pop().unwrap().token;
    let mut reply = transition(5);
    reply.reward = score(f64::INFINITY);
    assert_eq!(
        search.resolve_batch(&[(token, &reply)]),
        Err(BatchError {
            index: 0,
            error: Error::NonFiniteValue
        })
    );
    assert_eq!(search.root_handle(), None);
    assert!(search.take_released().is_empty());
    search.cancel_request(token).unwrap();
    search.step(1, &mut work);
    let retry = work.pop().unwrap();
    assert_eq!(retry.state.parent, 100);
    reply.reward = score(7.0);
    assert_eq!(
        search.resolve_batch(&[(retry.token, &reply), (token, &reply)]),
        Err(BatchError {
            index: 1,
            error: Error::UnknownToken
        })
    );
    assert!(search.take_released().is_empty());
    search.resolve_batch(&[(retry.token, &reply)]).unwrap();
    assert_eq!(search.root_handle(), Some(&5));
    assert_eq!(search.outcome().value(), score(-0.5));
    assert_eq!(search.take_released(), vec![100]);
    assert_eq!(search.into_handles(), vec![5]);
}

#[test]
fn recurrent_subsets_match_rowwise_replies_at_every_chance_and_decision() {
    let start = || {
        let mut s = ModelSearch::new(
            &dice_prediction(Dice::new(5)),
            Config {
                variance: true,
                ..Config::default()
            },
        )
        .unwrap();
        s.begin(Spec::halving(512)).unwrap();
        s
    };
    let (mut batch, mut single) = (start(), start());
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut widest = 0;
    for _ in 0..1024 {
        let report = batch.step(16, &mut left);
        assert_eq!(report, single.step(16, &mut right));
        if matches!(report.status, Status::Finished(_)) {
            break;
        }
        assert_eq!(left.len(), right.len());
        widest = widest.max(left.len());
        let results = left
            .iter()
            .map(|r| dice_transition(r.state))
            .collect::<Vec<_>>();
        let replies = left
            .iter()
            .zip(&results)
            .map(|(r, t)| (r.token, t))
            .collect::<Vec<_>>();
        for chunk in (0..replies.len()).step_by(5).rev() {
            let end = replies.len().min(chunk + 5);
            batch.resolve_batch(&replies[chunk..end]).unwrap();
            for i in chunk..end {
                assert_eq!(left[i].state, right[i].state);
                single.resolve(right[i].token, &results[i]).unwrap();
            }
            assert_eq!(batch.pending_requests(), single.pending_requests());
            assert_eq!(batch.outcome().actions(), single.outcome().actions());
            assert_eq!(
                batch.outcome().training_targets(),
                single.outcome().training_targets()
            );
            assert_eq!(batch.outcome().spread(0), single.outcome().spread(0));
            assert_eq!(
                batch.core.store.stats.reward,
                single.core.store.stats.reward
            );
            assert_eq!(batch.core.noise, single.core.noise);
        }
        left.clear();
        right.clear();
    }
    assert!(widest > 1);
    assert_eq!(batch.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(batch.into_handles(), single.into_handles());
}
