//! Tests of policy storage, prior order, and compaction.

use super::*;
use crate::game::ZeroSum;

#[test]
fn node_and_key_layouts_stay_compact() {
    assert!(size_of::<Node<ZeroSum>>() <= 72);
    assert_eq!(size_of::<(Key, u32)>(), 20);
}

#[test]
fn compaction_keeps_uniform_policies_small_and_chance_probabilities_exact() {
    let mut store = Store::new();
    let actions: Vec<u16> = (0..4096).collect();
    // Unreachable slices give every copied arena a new starting offset.
    let old = store.push(Kind::Awaiting, 1, ZeroSum(0.0), &[]);
    store.evaluate(old, ZeroSum(0.0), &[0, 1], &[3.0, 1.0]);
    store.touch(old, 1).unwrap();
    store.push_chance(&[(1, 0.5), (2, 0.5)], false);
    let root = store.push(Kind::Awaiting, 0, ZeroSum(0.0), &actions);
    let reverse: Vec<_> = actions.iter().copied().rev().collect();
    store.evaluate(root, ZeroSum(0.0), &reverse, &[0.0; 4096]);
    let decision = store.push(Kind::Awaiting, 1, ZeroSum(0.0), &[]);
    store.evaluate(decision, ZeroSum(0.0), &[3, 4, 5], &[0.0, 3.0, 1.0]);
    let chance = store.push_chance(&[(6, 1.0), (7, 2.0)], true);
    store.evaluate_chance(chance, ZeroSum(0.5));
    // This key folds to the same hash as zero.
    let collision = (1_u128 << 64) | (1 << 29);
    store.register(old, collision);
    store.register(root, u128::MAX);
    store.register(chance, 0);
    assert_eq!(store.find(collision), Some(old));
    assert_eq!(store.find(0), Some(chance));
    for (edge, child) in [(123, decision), (0, chance)] {
        let i = store.touch(root, edge).unwrap();
        store.stats.child[i] = child;
    }
    let (copy, order) = store.compact(root);
    assert_eq!(order, [root, decision, chance]);
    assert_eq!(copy.find(collision), None);
    assert_eq!(copy.find(u128::MAX), Some(0));
    assert_eq!(copy.find(0), Some(2));
    assert_eq!(copy.priors.len(), 3);
    assert_eq!(copy.probabilities.len(), 2);
    assert_eq!(copy.action(0, 0), Some(4095));
    assert_eq!(copy.prior(0, 4095), 1.0 / 4096.0);
    assert_eq!(copy.action(1, 0), Some(4));
    assert_eq!(copy.prior(1, 1), 0.25);
    assert_eq!(copy.probability(2, 0), 2.0 / 3.0);
    assert_eq!(copy.prior(2, 0), f64::from(2.0_f32 / 3.0));
    assert_eq!(copy.stats.child[copy.stat(0, 0).unwrap()], 2);
    assert_eq!(copy.stats.child[copy.stat(0, 123).unwrap()], 1);
}

#[test]
fn both_edge_layouts_match_a_stable_sort_of_the_normalized_priors() {
    let actions = [4, 3, 2, 1, 0];
    let mut store = Store::new();
    for priors in [
        [0.0, -1.0, -2.0, 0.0, -3.0],
        [1.0; 5],
        [5.0, 3.0, 3.0, 0.0, -1.0],
        [0.0, 1.0, 3.0, 4.0, -1.0],
        [f32::MAX, f32::MIN_POSITIVE, 1.0, -0.0, 0.0],
        [2.0, 2.0, -0.0, -1.0, -2.0],
        [-0.0, 1.0, 0.0, -0.0, 0.0],
    ] {
        let total: f64 = priors
            .iter()
            .copied()
            .filter(|&p| p > 0.)
            .map(f64::from)
            .sum();
        let mut expected = actions.map(|a| {
            let p = if total == 0.0 {
                0.2
            } else if priors[4 - a] <= 0.0 {
                0.0
            } else {
                (f64::from(priors[4 - a]) / total) as f32
            };
            (a, p)
        });
        expected.sort_by(|a, b| b.1.total_cmp(&a.1));
        for initial in [&[][..], &actions[..]] {
            let n = store.push(Kind::Awaiting, 0, ZeroSum(0.0), initial);
            store.evaluate(n, ZeroSum(0.0), &actions, &priors);
            for (e, (a, p)) in (0..).zip(expected) {
                assert_eq!(store.action(n, e), Some(a));
                assert_eq!(store.prior(n, e).to_bits(), f64::from(p).to_bits());
                assert_eq!(store.stat(n, e), None);
            }
            let mass: f64 = expected.iter().map(|&(_, p)| f64::from(p)).sum();
            assert_eq!(store.node(n).unwrap().untouched_mass, mass);
        }
    }
}

#[test]
fn evaluation_sorts_edges_by_prior_keeping_ties_in_order() {
    let mut store: Store<u8, ZeroSum> = Store::new();
    let n = store.push(Kind::Awaiting, 0, ZeroSum(0.0), &[10, 11, 12, 13]);
    store.evaluate(n, ZeroSum(0.5), &[10, 11, 12, 13], &[0.1, 0.4, 0.1, 0.4]);
    assert_eq!(store.actions, vec![11, 13, 10, 12]);
    assert_eq!(store.node(n).map(|x| x.kind), Some(Kind::Decision));
    assert_eq!(store.value(n), ZeroSum(0.5));
}

fn permuted(seed: u64) -> Store<u8, ZeroSum> {
    Store::configured(crate::search::Config {
        seed,
        shuffle_equal_priors: true,
        ..crate::search::Config::default()
    })
}

fn menu(store: &Store<u8, ZeroSum>, n: u32) -> Vec<u8> {
    (0..store.node(n).unwrap().len)
        .map(|e| store.action(n, e).unwrap())
        .collect()
}

#[test]
fn shuffle_preserves_group_mass_priority_and_chance_order() {
    let actions = [0_u8, 1, 2, 3, 4, 5, 6];
    let weights = [4., 1., 4., 0., 1., 2., 0.];
    let sorted = [4., 4., 2., 1., 1., 0., 0.];
    let mut variants = std::collections::HashSet::new();
    for seed in 0..64 {
        let mut store = permuted(seed);
        let n = store.push(Kind::Awaiting, 0, ZeroSum::zero(), &actions);
        store.evaluate(n, ZeroSum::zero(), &actions, &weights);
        let order = menu(&store, n);
        let mut check = order.clone();
        check.sort_unstable();
        assert_eq!(check, actions);
        for (e, (&action, weight)) in order.iter().zip(sorted).enumerate() {
            assert_eq!(weights[usize::from(action)], weight);
            assert_eq!(store.prior(n, e as u32), f64::from(weight / 12.0_f32));
        }
        variants.insert(order);
        let chance = store.push_chance(&[(4, 1.0), (3, 1.0), (1, 2.0), (2, 1.0)], false);
        assert_eq!(menu(&store, chance), [1, 4, 3, 2]);
        assert_eq!(store.probability(chance, 0), 0.4);
        assert_eq!(store.probability(chance, 3), 0.2);
    }
    assert_eq!(variants.len(), 8);
}

#[test]
fn order_depends_on_node_allocation_not_evaluation_order_or_reserved_space() {
    let actions = [0, 1, 2, 3, 4, 5, 6, 7];
    let allocate = |initial: &[u8], nodes: [u32; 3]| {
        let mut store = permuted(317);
        for _ in 0..3 {
            store.push(Kind::Awaiting, 0, ZeroSum::zero(), initial);
        }
        for n in nodes {
            let priors = match n {
                0 => [0.; 8],
                1 => [1.; 8],
                _ => [1., 2., 1., 1., 1., 1., 2., 3.],
            };
            store.evaluate(n, ZeroSum::zero(), &actions, &priors);
        }
        store
    };
    let a = allocate(&[], [2, 1, 0]);
    let b = allocate(&actions, [0, 1, 2]);
    for n in 0..3 {
        assert_eq!(menu(&a, n), menu(&b, n));
    }
    assert_ne!(menu(&a, 0), menu(&a, 1));
    for n in 0..2 {
        assert!(matches!(a.node(n).unwrap().priors, Priors::Uniform(0.125)));
    }
    let (mut copy, order) = a.compact(1);
    assert_eq!(order, [1]);
    assert_eq!(menu(&copy, 0), menu(&a, 1));
    // Retained and discarded decisions must not donate their draw to a new node.
    let n = copy.push(Kind::Awaiting, 0, ZeroSum::zero(), &[]);
    copy.evaluate(n, ZeroSum::zero(), &actions, &[1.; 8]);
    assert_ne!(menu(&copy, n), menu(&a, 1));
    let mut direct = b;
    for _ in 0..2 {
        let n = direct.push(Kind::Awaiting, 0, ZeroSum::zero(), &[]);
        direct.evaluate(n, ZeroSum::zero(), &actions, &[1.; 8]);
    }
    assert_eq!(menu(&copy, n), menu(&direct, 4));
}
