//! Box bounds of `N` players on Rolit, a multi-player game from the literature (`src/_testing/rolit.rs`), against its exact `max^n` values over every breaking of ties.

use std::collections::{HashMap, HashSet};

use super::_store::NONE;
use super::*;
use crate::_testing::rolit::{Rolit, RolitHashed, RolitUniform, maxn_values};
use crate::driver::Evaluator;

/// Search inputs with `budget`, `root`, no Gumbel noise, and statistics reset.
fn spec(budget: u32, root: RootPolicy) -> Spec<u8> {
    Spec {
        budget: Some(budget),
        root,
        noise: Noise::Zero,
        exclude: Vec::new(),
        statistics: Statistics::Reset,
    }
}

/// Steps `search` with packets of `k`, evaluating every request, until it finishes.
fn drive<const P: usize, E: Evaluator<Rolit<P>>>(
    search: &mut Search<Rolit<P>>,
    evaluator: &mut E,
    k: u32,
) {
    let mut requests = Vec::new();
    let mut out = Vec::new();
    for _ in 0..1_000_000_u32 {
        requests.clear();
        let report = search.step(k, &mut requests);
        let batch: Vec<&Rolit<P>> = requests.iter().map(|r| &r.state).collect();
        out.clear();
        evaluator.evaluate(&batch, &mut out);
        for (r, e) in requests.iter().zip(&out) {
            search.resolve(r.token, e.as_evaluation()).unwrap();
        }
        if matches!(report.status, Status::Finished(_)) {
            return;
        }
    }
    panic!("the search did not finish");
}

/// Checks that the box of every node reachable from the root holds every `max^n` value of its state, and that an exact node has a single such value, its own.
fn assert_boxes_sound<const P: usize>(
    search: &Search<Rolit<P>>,
    label: &str,
    memo: &mut HashMap<Rolit<P>, Vec<[f64; P]>>,
) {
    let mut seen = HashSet::new();
    let mut stack = vec![(search.root, search.root_state)];
    while let Some((n, state)) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        let reference = maxn_values(&state, memo);
        for p in 0..P {
            let Some((lo, hi)) = search.store.interval(n, p as u8) else {
                continue;
            };
            for v in &reference {
                assert!(
                    lo <= v[p] && v[p] <= hi,
                    "{label}, node {n}, player {p}: {} outside [{lo}, {hi}]",
                    v[p]
                );
            }
        }
        if search.store.exact(n) {
            assert_eq!(
                reference.len(),
                1,
                "{label}, node {n}: exact with {reference:?}"
            );
            let value = search.store.value(n);
            for (p, &exact) in reference[0].iter().enumerate() {
                assert_eq!(value.of(p as u8), exact, "{label}, node {n}, player {p}");
            }
        }
        for i in search.store.touched(n) {
            let (edge, child) = (search.store.stats.edge[i], search.store.stats.child[i]);
            if child == NONE {
                continue;
            }
            let mut next = state;
            next.play(search.store.action(n, edge).unwrap());
            stack.push((child, next));
        }
    }
}

/// Searches positions of `P` players with `empties` empty squares under every budget, root, evaluator, and packet size, and checks every box.
fn check_boxes<const P: usize>(seeds: std::ops::Range<u64>, empties: usize) {
    for seed in seeds {
        let root = Rolit::<P>::random_position(4, empties, seed);
        let mut memo = HashMap::new();
        let config = Config {
            seed,
            ..Config::default()
        };
        for budget in [32, 256, 2048] {
            for policy in [RootPolicy::Halving { candidates: 4 }, RootPolicy::Interior] {
                for k in [1, 4] {
                    let label =
                        format!("{P} players, seed {seed}, budget {budget}, {policy:?}, k {k}");
                    let mut search = Search::new(root, config);
                    search.begin(spec(budget, policy)).unwrap();
                    drive(&mut search, &mut RolitUniform, k);
                    assert_boxes_sound(&search, &label, &mut memo);
                    let mut search = Search::new(root, config);
                    search.begin(spec(budget, policy)).unwrap();
                    drive(&mut search, &mut RolitHashed, k);
                    assert_boxes_sound(&search, &format!("{label}, hashed"), &mut memo);
                }
            }
        }
    }
}

/// Every box of three- and four-player Rolit holds every `max^n` value of its position.
#[test]
fn boxes_contain_every_maxn_value_in_rolit() {
    check_boxes::<3>(0..60, 7);
    check_boxes::<4>(0..30, 6);
}

/// A solved root of three-player Rolit plays an action that can give the mover its best `max^n` value.
#[test]
fn a_solved_rolit_root_plays_a_maxn_action() {
    let mut solved = 0;
    for seed in 0..60 {
        let root = Rolit::<3>::random_position(4, 7, seed);
        let mut search = Search::new(
            root,
            Config {
                seed,
                ..Config::default()
            },
        );
        search.begin(spec(20_000, RootPolicy::Interior)).unwrap();
        drive(&mut search, &mut RolitUniform, 1);
        let mut memo = HashMap::new();
        assert_boxes_sound(&search, &format!("solved, seed {seed}"), &mut memo);
        if search.outcome().stop_reason() != Some(StopReason::Solved) {
            continue;
        }
        solved += 1;
        let action = search.outcome().played_action().unwrap();
        let mover = usize::from(root.mover);
        let best = maxn_values(&root, &mut memo)
            .iter()
            .map(|v| v[mover])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut child = root;
        child.play(action);
        assert!(
            maxn_values(&child, &mut memo)
                .iter()
                .any(|v| v[mover] == best),
            "seed {seed}: {action} cannot give the mover {best}"
        );
    }
    println!("{solved} of 60 Rolit roots solved");
    assert!(solved >= 1);
}
