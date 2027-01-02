//! Tests of [`Spill::Root`]: visits held on their path leave no flight behind, count in flight while their request is out, and return to the budget on cancellation.

use super::_flight_experiments::pipeline;
use super::*;
use crate::_testing::Uniform;
use crate::_testing::endgame::Heuristic;
use crate::_testing::othello::Othello;

fn search(spill: Spill, budget: u32) -> Search<Othello> {
    let mut search = Search::new(
        Othello::new(),
        Config {
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            spill,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    search
}

fn resolve_all(search: &mut Search<Othello>, requests: &[Request<Othello>]) {
    let mut out = Vec::new();
    let states: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
    crate::driver::Evaluator::evaluate(&mut Heuristic, &states, &mut out);
    for (r, e) in requests.iter().zip(&out) {
        search.resolve(r.token, e.as_evaluation()).unwrap();
    }
}

/// The visits in flight on the edges that nodes hold now; blocks that moved leave stale copies behind, which no node reads.
fn live_flight(search: &Search<Othello>) -> u64 {
    (0..u32::try_from(search.store.nodes.len()).unwrap_or(0))
        .filter_map(|n| search.store.node(n))
        .flat_map(|node| node.stats.off..node.stats.off + node.stats.len)
        .filter_map(|i| search.store.stats.flight.get(i as usize).copied())
        .sum()
}

fn root_flight(search: &Search<Othello>) -> u64 {
    let len = search.store.node(search.root).map_or(0, |n| n.len);
    (0..len)
        .filter_map(|e| search.store.stat(search.root, e))
        .filter_map(|i| search.store.stats.flight.get(i).copied())
        .sum()
}

#[test]
fn held_visits_leave_no_flight_once_their_requests_resolve() {
    for depth in [1, 2, 4] {
        let mut s = search(Spill::Root, 400);
        pipeline(&mut s, &mut Heuristic, 8, depth);
        assert!(s.drained(), "depth {depth}");
        assert_eq!(live_flight(&s), 0, "depth {depth}: flight left behind");
        let visits: u32 = s.outcome().actions().iter().map(|a| a.new_visits).sum();
        assert_eq!(visits, 400, "depth {depth}");
    }
}

#[test]
fn held_visits_count_in_flight_while_their_request_is_out() {
    let mut s = search(Spill::Root, 400);
    // The root takes the first visit for its own evaluation.
    let mut first = Vec::new();
    s.step(1, &mut first);
    resolve_all(&mut s, &first);
    let mut requests = Vec::new();
    let report = s.step(8, &mut requests);
    assert!(s.held > 0, "eight visits at a fresh root held none");
    assert_eq!(root_flight(&s), u64::from(report.placed + s.held));
    assert_eq!(s.in_flight, report.placed);
    let root = s.outcome().root_node();
    assert_eq!(
        root.touched_edges().map(|e| e.in_flight()).sum::<u64>(),
        root_flight(&s)
    );
    assert!(
        root.touched_edges()
            .all(|e| e.child.unwrap().pending() && e.value().is_none())
    );
    resolve_all(&mut s, &requests);
    assert!(
        s.outcome()
            .root_node()
            .edges()
            .all(|e| e.in_flight() == 0 && e.child.is_none_or(|n| !n.pending()))
    );
    assert_eq!(root_flight(&s), 0);
}

#[test]
fn polling_a_waiting_search_keeps_the_same_flight_until_a_request_closes() {
    for cancel in [false, true] {
        let mut s = search(Spill::Root, 400);
        let mut first = Vec::new();
        s.step(1, &mut first);
        resolve_all(&mut s, &first);
        let mut pending = Vec::new();
        let placed = s.step(32, &mut pending).placed;
        assert_eq!(placed, 4);
        let mut poll = Vec::new();
        assert_eq!(s.step(32, &mut poll).status, Status::Waiting);
        let flight = root_flight(&s);
        let held = |s: &Search<Othello>| s.paths.iter().map(|p| p.held.len()).sum::<usize>();
        let records = held(&s);
        for _ in 0..20 {
            assert_eq!(s.step(32, &mut poll), report(0, Status::Waiting));
            assert!(poll.is_empty());
            assert_eq!(root_flight(&s), flight);
            assert_eq!(held(&s), records);
        }
        if cancel {
            s.cancel();
        } else {
            resolve_all(&mut s, &pending);
        }
        assert_eq!(live_flight(&s), 0);
        assert!(s.step(32, &mut poll).placed > 0);
    }
}

#[test]
fn cancelling_returns_only_placed_visits_to_the_budget() {
    let mut s = search(Spill::Root, 400);
    let mut first = Vec::new();
    s.step(1, &mut first);
    resolve_all(&mut s, &first);
    let before: u64 = s.root_new.iter().sum();
    let mut requests = Vec::new();
    s.step(8, &mut requests);
    assert!(s.held > 0);
    s.cancel();
    assert!(s.drained());
    assert_eq!(s.root_new.iter().sum::<u64>(), before);
    assert_eq!(s.total_new, before);
    assert_eq!(live_flight(&s), 0);
}

#[test]
fn lateral_spill_holds_nothing() {
    let mut s = search(Spill::Lateral, 400);
    pipeline(&mut s, &mut Uniform, 8, 2);
    assert_eq!(s.held, 0);
    assert!(s.drained());
}

#[test]
fn placed_flight_excludes_held_visits() {
    let mut s = search(Spill::Root, 400);
    let mut first = Vec::new();
    s.step(1, &mut first);
    resolve_all(&mut s, &first);
    let mut requests = Vec::new();
    let report = s.step(8, &mut requests);
    assert!(s.held > 0);
    let len = s.store.node(s.root).map_or(0, |n| n.len);
    let placed: u32 = (0..len).map(|e| s.placed_in_flight(e)).sum();
    // The rule of the decided stop and the completed visits of the outcome read only these.
    assert_eq!(placed, report.placed);
    assert_eq!(u64::from(placed + s.held), root_flight(&s));
}

#[test]
fn withdrawing_one_request_returns_only_its_visits_and_holds() {
    for spill in [Spill::Root, Spill::Lateral] {
        let mut s = search(spill, 256);
        let mut pending = Vec::new();
        s.step(1, &mut pending);
        let root = pending.pop().unwrap();
        assert_eq!((s.in_flight(), s.pending_requests()), (0, 1));
        assert!(s.outcome().root_node().pending());
        s.cancel_request(root.token).unwrap();
        assert!(!s.outcome().root_node().pending());
        assert_eq!(s.outcome().visits(), (0, 0));
        assert!(s.drained());
        s.step(1, &mut pending);
        assert_eq!(s.cancel_request(root.token), Err(Error::UnknownToken));
        resolve_all(&mut s, &pending);
        pending.clear();

        assert!(s.root_pending.get().is_none());
        assert_eq!(s.step(32, &mut pending).placed, 4);
        assert!(s.root_pending.get().is_none());
        assert_eq!((0..4).map(|e| s.placed_in_flight(e)).sum::<u32>(), 4);
        assert_eq!(s.root_pending.get().unwrap().iter().sum::<u32>(), 4);
        assert_eq!(s.step(32, &mut pending).status, Status::Waiting);
        let dropped = pending.remove(1);
        let held = s.paths[dropped.token.index as usize]
            .held
            .iter()
            .map(|&(_, _, x)| u64::from(x))
            .sum::<u64>();
        let before = live_flight(&s);
        let mut other = search(spill, 256);
        assert_eq!(
            other.cancel_request(dropped.token),
            Err(Error::UnknownToken)
        );
        s.cancel_request(dropped.token).unwrap();
        assert_eq!(s.pending_requests(), pending.len());
        assert_eq!(live_flight(&s), before - held - 1);
        assert_eq!(s.outcome().visits(), (0, 3));
        assert_eq!(s.in_flight(), 3);
        assert_eq!(s.root_pending.get().unwrap().iter().sum::<u32>(), 3);
        assert_eq!(s.step(1, &mut pending).placed, 1);
        assert_eq!(pending.len(), 4);
        assert_eq!(s.cancel_request(dropped.token), Err(Error::UnknownToken));
        assert_eq!(s.outcome().visits(), (0, 4));
        resolve_all(&mut s, &pending);
        assert_eq!(live_flight(&s), 0);
        assert_eq!(s.outcome().visits(), (4, 4));
        assert!(s.root_pending.get().unwrap().iter().all(|&n| n == 0));
        assert!(s.drained());
        s.cancel();
        assert_eq!(s.cancel_request(dropped.token), Err(Error::StaleToken));
        super::_tests::run(&mut s, 8, &mut Heuristic);
        assert_eq!(s.outcome().visits(), (256, 256));
    }
}

#[test]
fn live_index_can_start_after_partial_returns_and_slot_reuse() {
    let mut s = search(Spill::Root, 256);
    let mut pending = Vec::new();
    s.step(1, &mut pending);
    resolve_all(&mut s, &pending);
    pending.clear();
    assert_eq!(s.step(8, &mut pending).placed, 4);
    resolve_all(&mut s, &pending[3..]);
    pending.pop();
    s.cancel_request(pending.remove(1).token).unwrap();
    assert_eq!(s.step(1, &mut pending).placed, 1);
    assert!(s.root_pending.get().is_none());
    let mut before = s.clone();
    let check = |live: &Search<Othello>| {
        for edge in 0..4 {
            let expected = live
                .paths
                .iter()
                .filter(|p| p.request.is_some() && p.steps.first() == Some(&(live.root, edge)))
                .count();
            assert_eq!(live.placed_in_flight(edge) as usize, expected);
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| check(&s));
        }
    });
    assert!(s.root_pending.get().is_some());
    let mut after = s.clone();
    for request in pending.iter().rev() {
        s.cancel_request(request.token).unwrap();
        check(&s);
        // The clones own distinct caches even when they initially share the same outstanding tokens.
        check(&after);
    }
    assert!(s.drained());
    assert!(before.root_pending.get().is_none());
    resolve_all(&mut before, &pending);
    resolve_all(&mut after, &pending);
    assert_eq!(before.outcome().actions(), after.outcome().actions());
    assert!(before.root_pending.get().is_none());
    let action = after.outcome().played_action().unwrap();
    after.advance(action).unwrap();
    assert!(after.root_pending.get().is_none());
}

#[test]
fn releasing_buffers_preserves_live_tokens_holds_and_later_search() {
    for spill in [Spill::Root, Spill::Lateral] {
        let mut search = search(spill, 256);
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        let root = requests[0].token;
        search.release_scratch();
        assert_eq!(search.pending_requests(), 1);
        resolve_all(&mut search, &requests);
        search.release_scratch();
        assert_eq!(search.cancel_request(root), Err(Error::UnknownToken));
        assert_eq!(search.paths.capacity(), 0);
        assert_eq!(search.free_paths.capacity(), 0);

        requests.clear();
        assert_eq!(search.step(8, &mut requests).placed, 4);
        let dropped = requests.remove(1).token;
        search.cancel_request(dropped).unwrap();
        let actions = search.outcome().actions();
        let placed = |s: &Search<Othello>| (0..4).map(|e| s.placed_in_flight(e)).sum::<u32>();
        assert_eq!(placed(&search), 3);
        assert!(search.root_pending.get().is_some());
        let flight = live_flight(&search);
        let mut snapshot = search.clone();
        assert!(snapshot.buffers.packet.is_none());
        assert!(search.buffers.packet.is_some());
        search.release_scratch();
        search.release_scratch();
        assert!(search.buffers.packet.is_none());
        assert!(search.root_pending.get().is_none());
        assert_eq!(live_flight(&search), flight);
        assert_eq!(search.outcome().actions(), actions);
        assert_eq!(placed(&search), 3);
        assert_eq!(search.pending_requests(), 3);
        for current in [&mut search, &mut snapshot] {
            assert_eq!(current.cancel_request(dropped), Err(Error::UnknownToken));
            assert_eq!(current.cancel_request(root), Err(Error::UnknownToken));
            resolve_all(current, &requests);
            assert_eq!(live_flight(current), 0);
            assert_eq!(current.outcome().visits(), (3, 3));
        }
        search.release_scratch();
        assert!(search.paths.is_empty());
        assert!(!snapshot.paths.is_empty());
        for current in [&mut search, &mut snapshot] {
            super::_tests::run(current, 8, &mut Heuristic);
            assert_eq!(current.outcome().visits(), (256, 256));
        }
        assert_eq!(search.outcome().actions(), snapshot.outcome().actions());
        assert_eq!(search.outcome().value(), snapshot.outcome().value());
        assert_eq!(
            search.outcome().node_count(),
            snapshot.outcome().node_count()
        );
    }
}
