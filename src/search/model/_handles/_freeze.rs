//! Tightening the bootstrap boundary must preserve ownership across pauses.

use super::*;
use crate::search::NodeKind;

type Tree = ModelSearch<usize, u8, ZeroSum>;

fn request(tree: &mut Tree) -> Request<Input<usize, u8>> {
    let mut batch = Vec::new();
    tree.step(1, &mut batch);
    assert_eq!(batch.len(), 1);
    batch.pop().unwrap()
}

fn reply(child: Prediction<usize, u8, ZeroSum>) -> Transition<usize, u8, ZeroSum> {
    Transition {
        reward: ZeroSum(1.),
        discount: 0.5,
        child,
    }
}

fn chance(handle: usize) -> Prediction<usize, u8, ZeroSum> {
    Prediction::Chance {
        handle,
        value: ZeroSum(4.),
        outcomes: vec![(7, 1.)],
    }
}

fn forced(action: u8) -> Spec<u8> {
    Spec {
        root: RootPolicy::Interior,
        exclude: (0..8).filter(|&a| a != action).collect(),
        noise: Noise::Zero,
        ..Spec::halving(4)
    }
}

fn forced_tree(node_limit: Option<u32>) -> Tree {
    let config = Config {
        search_single_action: true,
        node_limit,
        ..Config::default()
    };
    let mut tree = Tree::new(&decision(0), config).unwrap();
    tree.begin(forced(0)).unwrap();
    tree
}

#[test]
fn pending_root_keeps_its_parent_and_an_exhausted_horizon() {
    let mut tree =
        Tree::new_with_horizon(&decision(0), Config::default(), NonZeroU32::MIN).unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    tree.advance(3).unwrap();
    tree.begin(Spec::halving(4)).unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    let first = request(&mut tree);
    // Root inference is outstanding despite consuming no visit.
    assert_eq!((tree.pending_requests(), tree.in_flight()), (1, 0));
    assert_eq!(tree.freeze_horizon(), Err(Error::NotDrained));
    tree.cancel_request(first.token).unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    assert!(tree.take_released().is_empty());
    let retry = request(&mut tree);
    assert_eq!((retry.state.parent, retry.state.action), (0, 3));
    tree.resolve(retry.token, &reply(decision(1))).unwrap();
    assert!(tree.outcome().root_node().bootstrapped());
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    assert_eq!(tree.take_released(), [0, 1]);
    assert!(tree.into_handles().is_empty());
}

#[test]
fn cancelled_first_edge_counts_only_after_its_terminal_reply() {
    let mut tree = forced_tree(None);
    let first = request(&mut tree);
    tree.cancel_request(first.token).unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    assert_eq!(tree.root_handle(), Some(&0));
    let retry = request(&mut tree);
    assert_eq!(retry.state, first.state);
    tree.resolve(retry.token, &reply(Prediction::Terminal(ZeroSum(2.))))
        .unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), Some(NonZeroU32::MIN));
    assert!(tree.take_released().is_empty());
    tree.advance(retry.state.action).unwrap();
    assert!(!tree.outcome().root_node().bootstrapped());
    assert_eq!(tree.into_handles(), [0]);
}

#[test]
fn rejected_freeze_keeps_live_siblings_until_the_last_reply() {
    let mut tree = Tree::new(&decision(0), Config::default()).unwrap();
    tree.begin(Spec {
        exclude: (2..8).collect(),
        noise: Noise::Zero,
        ..Spec::halving(8)
    })
    .unwrap();
    let mut requests = Vec::new();
    tree.step(2, &mut requests);
    let live = requests.pop().unwrap();
    let end = requests.pop().unwrap();
    tree.resolve(live.token, &reply(chance(1))).unwrap();
    assert_eq!(tree.freeze_horizon(), Err(Error::NotDrained));
    assert_eq!(tree.outcome().visits(), (1, 2));
    assert!(tree.take_released().is_empty());
    let child = |tree: &Tree, action| {
        let edge = tree.outcome().root_node().edge(action).unwrap();
        let node = edge.child.unwrap();
        (
            node.kind(),
            node.bootstrapped(),
            tree.node_handle(node).copied(),
        )
    };
    assert_eq!(
        child(&tree, live.state.action),
        (NodeKind::Chance, false, Some(1))
    );
    tree.resolve(end.token, &reply(Prediction::Terminal(ZeroSum(2.))))
        .unwrap();
    let value = tree.outcome().value();
    for _ in 0..2 {
        assert_eq!(tree.freeze_horizon().unwrap(), Some(NonZeroU32::MIN));
        assert_eq!(tree.outcome().visits(), (2, 2));
        assert_eq!(tree.outcome().value(), value);
        assert_eq!(
            child(&tree, live.state.action),
            (NodeKind::Terminal, true, None)
        );
        assert_eq!(
            child(&tree, end.state.action),
            (NodeKind::Terminal, false, None)
        );
    }
    assert_eq!(tree.take_released(), [1]);
    assert_eq!(tree.into_handles(), [0]);
}

#[test]
fn cancelled_descendants_leave_capacity_for_another_root_edge() {
    let mut tree = forced_tree(Some(3));
    let live = request(&mut tree);
    tree.resolve(live.token, &reply(decision(1))).unwrap();
    let cancelled = request(&mut tree);
    assert_eq!(cancelled.state.parent, 1);
    tree.cancel_request(cancelled.token).unwrap();
    assert_eq!(tree.outcome().node_count(), 3);
    assert_eq!(tree.freeze_horizon().unwrap(), Some(NonZeroU32::MIN));
    assert_eq!(tree.outcome().node_count(), 2);
    assert_eq!(tree.take_released(), [1]);
    let leaf = tree.outcome().root_node().edge(0).unwrap().child.unwrap();
    assert!(leaf.bootstrapped());
    assert_eq!((leaf.edge_count(), leaf.touched_count()), (0, 0));

    tree.begin(Spec {
        statistics: Statistics::Keep,
        ..forced(1)
    })
    .unwrap();
    let other = request(&mut tree);
    assert_eq!((other.state.parent, other.state.action), (0, 1));
    tree.resolve(other.token, &reply(decision(2))).unwrap();
    assert_eq!(tree.take_released(), [2]);
    assert_eq!(tree.outcome().node_count(), 3);
    assert_eq!(tree.into_handles(), [0]);
}

#[test]
fn reset_keeps_unvisited_predictions_beyond_the_afterstate() {
    let mut tree = forced_tree(None);
    let first = request(&mut tree);
    tree.resolve(first.token, &reply(chance(1))).unwrap();
    let second = request(&mut tree);
    assert_eq!((second.state.parent, second.state.action), (1, 7));
    tree.resolve(second.token, &reply(decision(2))).unwrap();

    tree.begin(forced(0)).unwrap();
    assert_eq!(tree.outcome().visits(), (0, 0));
    assert_eq!(tree.freeze_horizon().unwrap(), NonZeroU32::new(2));
    assert_eq!(tree.take_released(), [2]);
    let mut requests = Vec::new();
    for _ in 0..4 {
        tree.step(1, &mut requests);
        assert!(requests.is_empty());
    }
    assert_eq!(tree.outcome().visits(), (4, 4));
    tree.advance(0).unwrap();
    assert_eq!(tree.root_handle(), Some(&1));
    assert_eq!(tree.take_released(), [0]);
    assert_eq!(tree.freeze_horizon().unwrap(), Some(NonZeroU32::MIN));
    tree.advance(7).unwrap();
    assert_eq!(tree.freeze_horizon().unwrap(), None);
    assert_eq!(tree.into_handles(), [1]);
}

#[test]
fn a_new_boundary_can_finish_visits_after_a_node_limit_stop() {
    let mut tree = forced_tree(Some(2));
    let first = request(&mut tree);
    tree.resolve(first.token, &reply(chance(1))).unwrap();
    let mut requests = Vec::new();
    assert_eq!(
        tree.step(1, &mut requests).status,
        Status::Finished(StopReason::NodeLimit)
    );
    assert_eq!(tree.outcome().visits().1, 1);
    assert_eq!(tree.freeze_horizon().unwrap(), Some(NonZeroU32::MIN));
    for _ in 1..4 {
        assert_eq!(tree.step(1, &mut requests).placed, 1);
    }
    assert!(requests.is_empty());
    assert_eq!(tree.outcome().node_count(), 2);
    tree.freeze_horizon().unwrap();
    assert_eq!(
        tree.step(1, &mut requests).status,
        Status::Finished(StopReason::Budget)
    );
    assert_eq!(tree.outcome().visits().1, 4);
}
