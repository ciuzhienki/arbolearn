//! Pause and resume only at drained boundaries.

use super::*;

#[test]
fn inspecting_a_search_can_pause_before_the_root_or_between_complete_rounds() {
    use crate::driver::{single, single_until};

    for k in [1, 8, 64] {
        let mut actual = Search::new(Othello::new(), Config::default());
        actual.begin(Spec::halving(512)).unwrap();
        let mut uninterrupted = actual.clone();
        single(&mut uninterrupted, &mut Hashed, k, || false).unwrap();
        single_until(&mut actual, &mut Hashed, k, |out| {
            assert_eq!(out.visits(), (0, 0));
            assert_eq!(out.root_node().kind(), NodeKind::Awaiting);
            true
        })
        .unwrap();
        assert!(actual.drained());
        assert!(actual.outcome().evaluation().is_none());
        let mut checkpoints = Vec::new();
        single_until(&mut actual, &mut Hashed, k, |out| {
            let (done, added) = out.visits();
            assert_eq!(done, added);
            assert!(!out.root_node().pending());
            assert!(out.root_node().edges().all(|edge| edge.in_flight() == 0));
            checkpoints.push((done, out.halving().map(|h| h.phase_index())));
            done >= 19
        })
        .unwrap();
        assert_eq!(&checkpoints[..2], &[(0, None), (0, Some(0))]);
        let &(paused, _) = checkpoints.last().unwrap();
        assert!((19..19 + u64::from(k)).contains(&paused));
        assert_eq!(actual.outcome().visits(), (paused, paused));
        assert!(actual.drained());
        assert_eq!(actual.outcome().stop_reason(), None);

        single_until(&mut actual, &mut Hashed, k, |_| false).unwrap();
        let end = actual.outcome();
        assert_eq!(end.stop_reason(), Some(StopReason::Budget));
        assert_eq!(end.actions(), uninterrupted.outcome().actions());
        assert_eq!(end.played_action(), uninterrupted.outcome().played_action());
        assert_eq!(end.node_count(), uninterrupted.outcome().node_count());
    }
}

#[test]
fn pending_requests_reject_the_driver_before_reporting_progress() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(32)).unwrap();
    let mut pending = Vec::new();
    search.step(1, &mut pending);
    let mut called = false;
    let result = crate::driver::single_until(&mut search, &mut Uniform, 1, |_| {
        called = true;
        true
    });
    assert_eq!(result, Err(Error::NotDrained));
    assert!(!called);
    assert_eq!(search.pending_requests(), 1);
    search.cancel_request(pending[0].token).unwrap();
    crate::driver::single_until(&mut search, &mut Uniform, 1, |out| out.visits().0 == 10).unwrap();
    assert_eq!(search.outcome().visits(), (10, 10));
}

#[test]
fn pausing_one_tree_keeps_the_remaining_indices_and_batch_order() {
    use crate::driver::lockstep_until;

    for (k, limit) in [(0, 0), (1, usize::MAX), (7, 3), (64, 1)] {
        let mut group = [192, 96, 32, 256, 8].map(|budget| {
            let mut tree = Search::new(
                Othello::new(),
                Config {
                    seed: budget,
                    ..Config::default()
                },
            );
            tree.begin(Spec::halving(budget as u32)).unwrap();
            tree
        });
        let mut full = group.clone();
        lockstep(&mut full, &mut Hashed, k, || false).unwrap();
        let pause_at = [18, 0, u64::MAX, 8, u64::MAX];
        let mut trace = Vec::new();
        let mut pauses = [None; 5];
        lockstep_until(&mut group, &mut Hashed, k, limit, |i, out| {
            let (n, added) = out.visits();
            assert_eq!(n, added);
            assert!(out.root_node().edges().all(|e| e.in_flight() == 0));
            assert!(pauses[i].is_none());
            trace.push(i);
            if added >= pause_at[i] {
                pauses[i] = Some(n);
                true
            } else {
                false
            }
        })
        .unwrap();
        assert_eq!(&trace[..9], &[0, 1, 2, 3, 4, 0, 2, 3, 4]);
        assert!(group[1].outcome().evaluation().is_none());
        for (i, tree) in group.iter().enumerate() {
            assert!(tree.drained());
            let out = tree.outcome();
            if pause_at[i] == u64::MAX {
                assert!(pauses[i].is_none());
                assert_eq!(out.stop_reason(), Some(StopReason::Budget));
            } else {
                let count = pauses[i].unwrap();
                assert_eq!(out.visits(), (count, count));
                assert!((pause_at[i]..pause_at[i] + u64::from(k.max(1))).contains(&count));
                assert_eq!(out.stop_reason(), None);
            }
        }
        lockstep(&mut group, &mut Hashed, k, || false).unwrap();
        for (tree, reference) in group.iter().zip(&full) {
            assert_eq!(tree.outcome().actions(), reference.outcome().actions());
            assert_eq!(
                tree.outcome().node_count(),
                reference.outcome().node_count()
            );
            assert_eq!(
                tree.outcome().played_action(),
                reference.outcome().played_action()
            );
        }
    }
}

#[test]
fn a_failed_pause_check_cannot_leave_part_of_a_round_in_flight() {
    use crate::driver::lockstep_until;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let mut group = [0, 1, 2].map(|seed| {
        let mut tree = Search::new(
            Othello::new(),
            Config {
                seed,
                ..Config::default()
            },
        );
        tree.begin(Spec::halving(64)).unwrap();
        tree
    });
    let panic = catch_unwind(AssertUnwindSafe(|| {
        lockstep_until(&mut group, &mut Uniform, 1, 1, |i, out| {
            assert!(i < 2 || out.visits().1 < 4, "interrupt before a new round");
            false
        })
    }));
    assert!(panic.is_err());
    assert!(
        group
            .iter()
            .all(|s| s.drained() && s.outcome().visits() == (4, 4))
    );

    let mut pending = Vec::new();
    group[2].step(1, &mut pending);
    let mut calls = 0;
    let mut pause = |_, _: Outcome<'_, Othello>| {
        calls += 1;
        true
    };
    lockstep_until(&mut [], &mut Uniform, 1, 0, &mut pause).unwrap();
    assert_eq!(
        lockstep_until(&mut group, &mut Uniform, 1, 0, pause),
        Err(Error::NotDrained)
    );
    assert_eq!(calls, 0);
    group[2].cancel_request(pending[0].token).unwrap();
    assert!(group.iter().all(Search::drained));
    lockstep_until(&mut group, &mut Uniform, 1, 0, |_, _| false).unwrap();
    assert!(group.iter().all(|s| s.outcome().visits() == (64, 64)));
}
