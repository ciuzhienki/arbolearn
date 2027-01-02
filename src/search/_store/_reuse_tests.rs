//! Checks and isolated timings for changing the root of a retained graph.

use super::{Kind, NONE, Parts, Store};
use crate::_testing::Uniform;
use crate::_testing::othello::Othello;
use crate::game::ZeroSum;
use crate::search::{Config, Search, Spec, Statistics};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn only_retained_parents_can_observe_a_root_during_backup() {
    let mut store = Store::new();
    let parent = store.push(Kind::Decision, 0, ZeroSum(0.0), &[0, 1]);
    let root = store.push(Kind::Decision, 0, ZeroSum(0.0), &[0, 1]);
    let child = store.push(Kind::Decision, 0, ZeroSum(0.0), &[0, 1]);
    store.nodes[root as usize].shared = true;
    for (node, edge, next) in [(parent, 0, root), (parent, 1, root), (root, 0, child)] {
        let i = store.touch(node, edge).unwrap();
        store.stats.child[i] = next;
    }
    let (tree, order) = store.compact(root);
    assert_eq!(order, [root, child]);
    assert!(!tree.nodes[0].shared);

    let i = store.touch(child, 1).unwrap();
    store.stats.child[i] = root;
    let (cycle, order) = store.compact(root);
    assert_eq!(order, [root, child]);
    assert!(cycle.nodes[0].shared);
    assert!(cycle.compact(0).0.nodes[0].shared);
}

#[test]
fn compaction_remaps_cycles_chance_bounds_paths_and_keys_together() {
    for variance in [false, true] {
        for rewards in [false, true] {
            let mut store = Store::new();
            store.rewards = rewards;
            store.enclose = !rewards;
            store.variance = variance;
            store.initialize_bounds(Some((ZeroSum(-1.), ZeroSum(1.))));
            let dropped = store.push(Kind::Terminal, 0, ZeroSum(0.5), &[]);
            let terminal = store.push(Kind::Terminal, 0, ZeroSum(1.), &[]);
            let chance = store.push_chance(&[(8, 0.125), (4, 0.875)], true);
            store.evaluate_chance(chance, ZeroSum(0.25));
            let root = store.push(Kind::Awaiting, 0, ZeroSum(0.), &[0, 1, 2, 3, 4]);
            store.evaluate(
                root,
                ZeroSum(0.125),
                &[0, 1, 2, 3, 4],
                &[2., 3., 5., 7., 11.],
            );
            for n in [dropped, terminal, chance, root] {
                store.register(n, u128::from(n) + 100);
                let bound = store.bound_mut(n).unwrap();
                bound.seen = 33;
                bound.quiet = 19;
                for p in [0, 1] {
                    store.set_spread(
                        n,
                        p,
                        Parts {
                            noise: f64::from(n),
                            luck: f64::from(p),
                        },
                    );
                }
            }
            for (n, e, child) in [
                (root, 4, chance),
                (root, 0, terminal),
                (root, 1, chance),
                (chance, 0, terminal),
                (chance, 1, root),
            ] {
                let i = store.touch(n, e).unwrap();
                store.stats.child[i] = child;
                store.stats.visits[i] = u64::from(e) + 1;
                store.stats.q[i] = ZeroSum(0.25 * f64::from(e));
                if rewards {
                    store.stats.reward[i] = (ZeroSum(-0.2), 0.7);
                }
            }
            store.add_path_results(root, 0, 1, ZeroSum(0.));
            store.add_path_results(dropped, 1, 2, ZeroSum(-1.));
            let (mut copy, order) = store.compact(root);
            assert_eq!(copy.enclose, store.enclose);
            assert_eq!(order, [root, chance, terminal]);
            assert_eq!(copy.table.len(), order.len());
            assert_eq!(copy.path.len(), 1);
            let r = copy.path_results(0, 0).unwrap();
            assert_eq!((r.count, r.mean()), (1, ZeroSum(0.)));
            assert_eq!(copy.find(100), None);
            assert_eq!(copy.spreads.len(), if variance { 6 } else { 0 });
            assert_eq!(copy.stats.edge.len(), 6);
            assert_eq!(copy.stats.reward.len(), if rewards { 6 } else { 0 });
            assert!(copy.nodes[0].shared);
            for (n, &old) in (0..).zip(&order) {
                assert_eq!(copy.find(u128::from(old) + 100), Some(n));
                let a = store.bound(old).unwrap();
                let b = copy.bound(n).unwrap();
                assert_eq!(
                    (b.lo, b.hi, b.proof, b.proof_edge),
                    (a.lo, a.hi, a.proof, a.proof_edge)
                );
                assert_eq!((b.seen, b.quiet), (0, 0));
                for p in [0, 1] {
                    assert_eq!(store.spread(old, p), copy.spread(n, p));
                }
                assert_eq!(copy.node(n).unwrap().len, store.node(old).unwrap().len);
                for e in 0..store.node(old).unwrap().len {
                    assert_eq!(copy.action(n, e), store.action(old, e));
                    assert_eq!(copy.probability(n, e), store.probability(old, e));
                    let Some(i) = store.stat(old, e) else {
                        assert_eq!(copy.stat(n, e), None);
                        continue;
                    };
                    let j = copy.stat(n, e).unwrap();
                    assert_eq!(order[copy.stats.child[j] as usize], store.stats.child[i]);
                    assert_eq!(copy.stats.visits[j], store.stats.visits[i]);
                    assert_eq!(copy.stats.q[j], store.stats.q[i]);
                    assert_eq!(copy.reward(j), store.reward(i));
                }
            }
            // Consume the padding slot and then move the first block without disturbing the second.
            for edge in [2, 3] {
                let slot = copy.touch(0, edge).unwrap();
                assert_eq!(copy.stats.child[slot], NONE);
                assert_eq!(copy.stats.visits[slot], 0);
                assert_eq!(copy.reward(slot), (ZeroSum(0.), 1.));
            }
            assert_eq!(copy.stats.child[copy.stat(1, 1).unwrap()], 0);
            assert_eq!(copy.stats.child[copy.stat(0, 4).unwrap()], 1);
        }
    }
}

/// Time just the move, including key filtering and returning the discarded storage. Check the whole line.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn reuse_cost_of_played_lines() {
    for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Extend] {
        let (mut source, mut kept, mut moves, mut ns) = (0, 0, 0_u64, 0);
        for seed in 0..4 {
            let mut search = Search::new(
                Othello::new(),
                Config {
                    seed,
                    ..Config::default()
                },
            );
            for _ in 0..24 {
                search
                    .begin(Spec {
                        statistics,
                        ..Spec::halving(1024)
                    })
                    .unwrap();
                crate::driver::single(&mut search, &mut Uniform, 4, || false).unwrap();
                let action = search.outcome().played_action().unwrap();
                moves = moves.wrapping_mul(131).wrapping_add(u64::from(action));
                source += search.outcome().node_count();
                let start = Instant::now();
                search.advance(action).unwrap();
                ns += start.elapsed().as_nanos();
                kept += search.outcome().node_count();
            }
            crate::search::_graph::assert_drained_graph(&search);
        }
        println!("reuse {statistics:?} source={source} kept={kept} moves={moves} ns={ns}");
    }
}

/// Allocated element capacity in the copied graph and its index order for the uniform fixture.
fn reserved_bytes(store: &Store<u16, ZeroSum>, order: &Vec<u32>) -> usize {
    fn bytes<T>(v: &Vec<T>) -> usize {
        v.capacity() * size_of::<T>()
    }
    bytes(order)
        + bytes(&store.nodes)
        + bytes(&store.actions)
        + bytes(&store.bounds)
        + bytes(&store.slot)
        + bytes(&store.spreads)
        + bytes(&store.stats.edge)
        + bytes(&store.stats.visits)
        + bytes(&store.stats.flight)
        + bytes(&store.stats.q)
        + bytes(&store.stats.child)
        + bytes(&store.stats.reward)
}

/// Separate a wide action table from the cost of playing and evaluating moves.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn reuse_cost_of_wide_slices() {
    let actions: Vec<u16> = (0..8192).collect();
    for rewards in [false, true] {
        let mut store = Store::new();
        store.rewards = rewards;
        store.variance = rewards;
        store.initialize_bounds(Some((ZeroSum(-1.), ZeroSum(1.))));
        let root = store.push(Kind::Awaiting, 0, ZeroSum(0.), &actions);
        store.evaluate(root, ZeroSum(0.), &actions, &vec![1.; actions.len()]);
        for edge in (0..8192).rev().step_by(3) {
            let slot = store.touch(root, edge).unwrap();
            store.stats.child[slot] = store.push(Kind::Terminal, 0, ZeroSum(1.), &[]);
            if rewards {
                store.stats.reward[slot] = (ZeroSum(0.25), 0.5);
            }
        }
        let bytes = {
            let (copy, order) = store.compact(root);
            reserved_bytes(&copy, &order)
        };
        let start = Instant::now();
        let mut kept = 0;
        for _ in 0..256 {
            let graph = black_box(store.compact(root));
            kept += graph.0.nodes.len();
        }
        let ns = start.elapsed().as_nanos();
        println!("reuse wide-{rewards} kept={kept} bytes={bytes} ns={ns}");
    }
}
