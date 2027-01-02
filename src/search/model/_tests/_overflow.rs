//! Finite inputs can overflow on a single edge or farther up the path.

use super::*;

type Pair = GeneralSum<2>;
type Node = Prediction<u32, u8, Pair>;
type Session = ModelSearch<u32, u8, Pair>;

fn decision(handle: u32, value: Pair) -> Node {
    Prediction::Decision {
        handle,
        player: 0,
        value,
        actions: vec![0],
        priors: vec![1.],
    }
}

fn start() -> Session {
    let config = Config {
        search_single_action: true,
        ..Config::default()
    };
    let mut tree = Session::new(&decision(0, Pair::zero()), config).unwrap();
    tree.begin(deterministic(128)).unwrap();
    tree
}

fn request(tree: &mut Session) -> Request<Input<u32, u8>> {
    let mut requests = Vec::new();
    tree.step(1, &mut requests);
    assert_eq!(requests.len(), 1);
    requests.pop().unwrap()
}

fn install(tree: &mut Session, reward: Pair, discount: f64, child: Node) {
    let token = request(tree).token;
    tree.resolve(
        token,
        &Transition {
            reward,
            discount,
            child,
        },
    )
    .unwrap();
}

#[test]
fn a_guarded_decision_bounds_the_mean_before_kl_charges() {
    use crate::root::{PriorUpdate, PriorValue};
    let evaluate = |reward, gap: f64, update| {
        let config = Config {
            search_single_action: true,
            interior: Interior::Uct { c: 0. },
            ..Config::default()
        };
        let mut tree = Session::new(&decision(0, Pair::zero()), config).unwrap();
        tree.begin(deterministic(3)).unwrap();
        let choice = Node::Decision {
            handle: 1,
            player: 0,
            value: Pair::zero(),
            actions: vec![0, 1],
            priors: vec![1., 1.],
        };
        install(&mut tree, reward, 1., choice);
        for _ in 0..2 {
            let work = request(&mut tree);
            let q = -gap * f64::from(work.state.action);
            tree.resolve(
                work.token,
                &Transition {
                    reward: Pair::zero(),
                    discount: 1.,
                    child: Node::Terminal(GeneralSum([q, 0.])),
                },
            )
            .unwrap();
        }
        tree.outcome().revalue(update).map(|rows| rows[0].value)
    };
    let pay = |beta| PriorUpdate::new(beta).with_value(PriorValue::Transfer);
    let m = f64::MAX;
    // Both outcomes give player one zero. Only a transfer credits that player.
    let reference = evaluate(Pair::zero(), 1., pay(1.)).unwrap();
    assert!(reference.0[1] > 0.);
    let guarded = evaluate(GeneralSum([m, 0.]), 1., pay(1.)).unwrap();
    assert_eq!(guarded.0[1], reference.0[1]);

    // Rounding the second probability to zero makes the supported range
    // a singleton. The selected action still has to pay for its policy.
    let soft = PriorUpdate::new(1024.).with_value(PriorValue::Soft);
    let guarded = evaluate(GeneralSum([0., m]), 1., soft).unwrap();
    assert!((guarded.0[0] * 1024. + 2_f64.ln()).abs() < 1e-14);

    // The same transfer can legitimately overflow the incoming edge.
    let gap = 2f64.powi(976);
    assert_eq!(
        evaluate(GeneralSum([0., m]), gap, pay(1. / gap)),
        Err(crate::root::Error::NonFinite)
    );
}

#[test]
fn threshold_ties_overflow_but_cancellation_and_zero_discount_are_valid() {
    let m = f64::MAX;
    let h = 2f64.powi(970);
    // m = 2^1024 - 2h, so d*m = m - 2h + 2^918 exactly.
    // Adding tie reaches m - h, halfway between m and its even
    // predecessor. Rounding the product first would lose the 2^918.
    let d = 1f64.next_down();
    let tie = h - 2f64.powi(918);
    for sign in [-1., 1.] {
        let edge = |r, discount| Transition::<(), u8, f64> {
            reward: sign * r,
            discount,
            child: Prediction::Terminal(sign * m),
        };
        for r in [h, m] {
            assert_eq!(edge(r, 1.).check(), Err(Error::NonFiniteValue));
            assert_eq!(edge(r, 1.).check_ordered(), Err(Error::NonFiniteValue));
        }
        for (r, d, expected) in [
            (h.next_down(), 1., m),
            (m, 0., m),
            (-m, 1., 0.),
            (tie.next_down(), d, m.next_down()),
            (tie, d, m.next_down()),
            (tie.next_up(), d, m),
            (h, d, m),
        ] {
            let reply = edge(r, d);
            reply.check().unwrap();
            reply.check_ordered().unwrap();
            assert_eq!(reply.action_value(), sign * expected);
        }
    }
}

#[test]
fn a_real_cutoff_checks_the_edge_but_a_pending_root_discards_it() {
    let m = GeneralSum([0., f64::MAX]);
    let mut reply = Transition {
        reward: m,
        discount: 1.,
        child: decision(1, m),
    };
    let mut cutoff = start();
    cutoff.set_initial_horizon(NonZeroU32::MIN);
    let token = request(&mut cutoff).token;
    assert_eq!(cutoff.resolve(token, &reply), Err(Error::NonFiniteValue));
    assert_eq!(cutoff.pending_requests(), 1);
    assert!(cutoff.take_released().is_empty());
    let mut pending = start();
    pending.advance(0).unwrap();
    pending.begin(deterministic(1)).unwrap();
    let root = request(&mut pending);
    pending.resolve(root.token, &reply).unwrap();
    assert_eq!(pending.root_handle(), Some(&1));
    assert_eq!(pending.take_released(), [0]);
    assert!(!pending.core.store.guard_returns);
    reply.discount = 0.;
    cutoff.resolve(token, &reply).unwrap();
    assert_eq!(cutoff.take_released(), [1]);
    assert_eq!(
        cutoff.outcome().root_node().edge(0).unwrap().value(),
        Some(m)
    );
}

#[test]
fn a_bad_coordinate_above_a_decision_and_afterstate_leaves_the_path_open() {
    let m = GeneralSum([0., f64::MAX]);
    let zero = Pair::zero();
    for chance_first in [false, true] {
        let mut tree = start();
        let chance = Node::Chance {
            handle: 1,
            value: zero,
            outcomes: vec![(0, 1.)],
        };
        let mut children = [decision(2, zero), chance];
        if chance_first {
            children.reverse();
        }
        let [a, b] = children;
        install(&mut tree, m, 1., a);
        install(&mut tree, zero, 0.5, b);
        let token = request(&mut tree).token;
        let before = tree.outcome().actions();
        let mut reply = Transition {
            reward: zero,
            discount: 1.,
            child: Node::Terminal(m),
        };
        reply.check().unwrap();
        assert_eq!(tree.resolve(token, &reply), Err(Error::NonFiniteValue));
        assert_eq!(tree.outcome().actions(), before);
        assert_eq!(tree.in_flight(), 1);
        assert_eq!(tree.pending_requests(), 1);
        assert!(tree.take_released().is_empty());
        reply.child = Node::Terminal(GeneralSum([4., -f64::MAX]));
        tree.resolve(token, &reply).unwrap();
        assert!(tree.drained());
        let q = tree.outcome().root_node().edge(0).unwrap().value().unwrap();
        assert_eq!(q.0[0], 2. / 3.);
        assert!(q.0[1].is_finite() && q.0[1] > 0.);
    }
}

#[test]
fn cached_means_cannot_round_past_a_checked_endpoint() {
    let limit = 2f64.powi(970);
    let x = limit.next_down();
    // Visit 105 rounds up even if every value was x. A chance mean
    // with three distinct slots can cross the same boundary.
    assert_eq!((x + 104. * x) * (1. / 105.), limit);
    assert_eq!(
        5. / 13. * x + 4. / 13. * x + 4. / 13. * x.next_down(),
        limit
    );
    let pair = |v: f64| GeneralSum([v, -v]);
    let m = pair(f64::MAX);
    for chance in [false, true] {
        let mut tree = start();
        install(&mut tree, Pair::zero(), 1., decision(1, Pair::zero()));
        let child = if chance {
            Node::Chance {
                handle: 2,
                value: pair(x),
                outcomes: vec![(0, 5.), (1, 4.), (2, 4.)],
            }
        } else {
            decision(2, pair(x))
        };
        install(&mut tree, m, 1., child);
        for _ in 0..if chance { 3 } else { 1 } {
            let work = request(&mut tree);
            let value = if work.state.action == 2 {
                x.next_down()
            } else {
                x
            };
            tree.resolve(
                work.token,
                &Transition {
                    reward: Pair::zero(),
                    discount: 1.,
                    child: Node::Terminal(pair(value)),
                },
            )
            .unwrap();
        }
        tree.advance(0).unwrap();
        for _ in 0..2 {
            tree.begin(Spec {
                statistics: Statistics::Reset,
                ..deterministic(128)
            })
            .unwrap();
            let mut work = Vec::new();
            for _ in 0..128 {
                tree.step(1, &mut work);
                assert!(work.is_empty());
                assert_eq!(tree.outcome().root_node().edge(0).unwrap().value(), Some(m));
            }
            let out = tree.outcome();
            let replay = out.replay_horizon(NonZeroU32::new(3).unwrap()).unwrap();
            assert_eq!(replay[0].value, m);
            for rule in [crate::root::Rule::GREEDY, crate::root::Rule::Visits] {
                assert_eq!(out.revalue(rule).unwrap()[0].value, m);
            }
            assert_eq!(tree.outcome().stop_reason(), Some(StopReason::Budget));
        }
    }
}
