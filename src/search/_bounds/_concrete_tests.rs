//! Bounds and solving checks on concrete games covering range sharing in Othello, extra turns with score differences ([`Kalah`]), draw-free connection ([`Hex`]), and multiplayer constant-sum box capture ([`Dots`]).

use std::collections::{HashMap, HashSet};

use crate::_testing::dots::{Dots, DotsUniform, maxn_values as dots_maxn};
use crate::_testing::hex::Hex;
use crate::_testing::kalah::Kalah;
use crate::_testing::othello::Othello;
use crate::_testing::{Bounded, Hashed, Inner, Uniform};
use crate::game::{Game, ZeroSum};
use crate::search::_reward_tests::assert_values_bounded;
use crate::search::_store::NONE;
use crate::search::_tests::run;
use crate::search::*;

/// Builds deterministic search inputs with `budget`, `root`, zero Gumbel noise, and reset statistics.
fn spec(budget: u32, root: RootPolicy) -> Spec<u8> {
    Spec {
        budget: Some(budget),
        root,
        noise: Noise::Zero,
        exclude: Vec::new(),
        statistics: Statistics::Reset,
    }
}

#[test]
fn sharing_the_range_preserves_search_across_resets_masks_and_reuse() {
    for interior in [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 2.0 },
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: Some(-1.0),
        },
    ] {
        let new = || {
            Search::new(
                Bounded(Othello::new()),
                Config {
                    interior,
                    variance: true,
                    ..Config::default()
                },
            )
        };
        let (mut shared, mut separate) = (new(), new());
        // Materialize every box in the reference, including all future nodes.
        separate.store.bound_mut(separate.root).unwrap();
        for (statistics, k, mask) in [
            (Statistics::Reset, 1, false),
            (Statistics::Keep, 8, true),
            (Statistics::Extend, 1, false),
            (Statistics::Reset, 1, false),
        ] {
            let mut inputs = spec(
                128,
                if interior == Interior::Tracking {
                    RootPolicy::Halving { candidates: 16 }
                } else {
                    RootPolicy::Interior
                },
            );
            inputs.statistics = statistics;
            if mask {
                inputs
                    .exclude
                    .push(shared.store.action(shared.root, 0).unwrap());
            }
            for search in [&mut shared, &mut separate] {
                search.begin(inputs.clone()).unwrap();
                run(search, k, &mut Inner(Hashed));
            }
            assert_eq!(shared.store.bounds.len(), 1);
            assert_eq!(separate.store.bounds.len(), separate.store.nodes.len());
            let (a, b) = (shared.outcome(), separate.outcome());
            assert_eq!(a.actions(), b.actions());
            assert_eq!(a.improved_policy(), b.improved_policy());
            assert_eq!(a.played_action(), b.played_action());
            assert_eq!(a.value(), b.value());
            let action = a.played_action().unwrap();
            shared.advance(action).unwrap();
            separate.advance(action).unwrap();
        }
    }
}

/// Checks that every reachable node's box encloses every `max^n` value vector of `Dots<P>` and that exact nodes hold the unique vector.
fn assert_dots_boxes_sound<const P: usize>(
    search: &Search<Dots<P>>,
    memo: &mut HashMap<u128, Vec<[f64; P]>>,
    label: &str,
) {
    let mut seen = HashSet::new();
    let mut stack = vec![(search.root, search.root_state)];
    while let Some((n, state)) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        let reference = dots_maxn(&state, memo);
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
            assert_eq!(reference.len(), 1, "{label}, node {n}: {reference:?}");
            let value = search.store.value(n);
            for (p, &want) in reference[0].iter().enumerate() {
                assert_eq!(value.of(p as u8), want, "{label}, node {n}, player {p}");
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

#[test]
fn kalah_score_bounds_and_extra_turns_match_minimax() {
    let mut memo = HashMap::new();
    for (pits, seeds) in [(2, 1), (2, 2), (3, 1)] {
        memo.clear();
        let root = Kalah::new(pits, seeds);
        let exact = f64::from(root.solve(&mut memo));
        for root_policy in [RootPolicy::Interior, RootPolicy::Halving { candidates: 4 }] {
            for k in [1, 4] {
                let mut search = Search::new(root, Config::default());
                search.begin(spec(4096, root_policy)).unwrap();
                run(&mut search, k, &mut Uniform);
                let label = format!("Kalah({pits}, {seeds}), {root_policy:?}, k {k}");
                assert_values_bounded(&search, |s| ZeroSum(f64::from(s.solve(&mut memo))), &label);
                assert_eq!(
                    search.outcome().stop_reason(),
                    Some(StopReason::Solved),
                    "{label}"
                );
                let played = search.outcome().played_action().unwrap();
                let mut next = root;
                next.play(played);
                assert_eq!(f64::from(next.solve(&mut memo)), exact, "{label}");
            }
        }
    }
}

#[test]
fn hex_solves_small_boards_without_draws() {
    let mut memo = HashMap::new();
    for side in [2, 3] {
        memo.clear();
        let root = Hex::new(side);
        let exact = f64::from(root.solve(&mut memo));
        for k in [1, 4] {
            let mut search = Search::new(root, Config::default());
            search.begin(spec(8192, RootPolicy::Interior)).unwrap();
            run(&mut search, k, &mut Uniform);
            let label = format!("Hex({side}), k {k}");
            assert_values_bounded(&search, |s| ZeroSum(f64::from(s.solve(&mut memo))), &label);
            if search.outcome().stop_reason() == Some(StopReason::Solved) {
                let played = search.outcome().played_action().unwrap();
                let mut next = root;
                next.play(played);
                assert_eq!(f64::from(next.solve(&mut memo)), exact, "{label}");
            }
        }
    }
    // 2 by 2 always solves immediately and selects a winning move.
    let mut search = Search::new(Hex::new(2), Config::default());
    search.begin(spec(512, RootPolicy::Interior)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
}

#[test]
fn dots_and_boxes_constant_sum_boxes_hold_for_three_and_four_players() {
    let mut memo3 = HashMap::new();
    let mut solved = 0;
    for seed in 0..20 {
        let root = Dots::<3>::random_position(2, 2, 6, seed);
        for k in [1, 4] {
            let mut search = Search::new(
                root,
                Config {
                    seed,
                    ..Config::default()
                },
            );
            assert_eq!(search.store.sum, Some(4.0));
            search.begin(spec(4096, RootPolicy::Interior)).unwrap();
            run(&mut search, k, &mut DotsUniform);
            assert_dots_boxes_sound(&search, &mut memo3, &format!("Dots<3> seed {seed} k {k}"));
            if k == 1 && search.outcome().stop_reason() == Some(StopReason::Solved) {
                solved += 1;
            }
        }
    }
    assert!(solved >= 1);

    let mut memo4 = HashMap::new();
    for seed in 0..10 {
        let root = Dots::<4>::random_position(2, 2, 5, seed);
        let mut search = Search::new(
            root,
            Config {
                seed,
                ..Config::default()
            },
        );
        assert_eq!(search.store.sum, Some(4.0));
        search.begin(spec(2048, RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut DotsUniform);
        assert_dots_boxes_sound(&search, &mut memo4, &format!("Dots<4> seed {seed}"));
    }
}

/// Pairwise reference for the allocation-free root test. Four moves admit every interval on {-1, 0, 1}, plus the same full range without a child.
#[test]
fn root_proofs_match_all_pairwise_interval_comparisons() {
    use crate::search::_store::Kind;

    let intervals = [
        None,
        Some((-1., 1.)),
        Some((-1., 0.)),
        Some((0., 1.)),
        Some((-1., -1.)),
        Some((0., 0.)),
        Some((1., 1.)),
    ];
    let mut s = Search::new(Bounded(Othello::new()), Config::default());
    s.begin(spec(0, RootPolicy::Halving { candidates: 2 }))
        .unwrap();
    run(&mut s, 1, &mut Uniform);
    let actions: Vec<_> = s
        .outcome()
        .actions()
        .into_iter()
        .map(|a| a.action)
        .collect();
    assert_eq!(actions.len(), 4);
    let children = intervals.map(|interval| {
        let Some((lo, hi)) = interval else {
            return NONE;
        };
        let id = s.store.push(Kind::Decision, 1, ZeroSum(0.), &[]);
        let b = s.store.bound_mut(id).unwrap();
        b.lo = ZeroSum(lo);
        b.hi = ZeroSum(hi);
        id
    });
    // Touch in a different order from the priors. Slots without a child also occur in real searches after a path check or cancellation.
    for e in [2, 0, 3, 1] {
        s.store.touch(s.root, e).unwrap();
    }
    let slots = [0, 1, 2, 3].map(|e| s.store.stat(s.root, e).unwrap());
    let mut cases = 0;
    for mask in 0_u32..16 {
        if mask.count_ones() > 2 {
            continue;
        }
        let allowed = |e: usize| mask & (1 << e) == 0;
        s.begin(Spec {
            exclude: (0..4)
                .filter(|&e| !allowed(e))
                .map(|e| actions[e])
                .collect(),
            statistics: Statistics::Keep,
            ..spec(0, RootPolicy::Halving { candidates: 2 })
        })
        .unwrap();
        run(&mut s, 1, &mut Uniform);
        for mut code in 0..intervals.len().pow(4) {
            let bounds = slots.map(|i| {
                let state = code % intervals.len();
                code /= intervals.len();
                s.store.stats.child[i] = children[state];
                intervals[state].unwrap_or((-1., 1.))
            });
            let proves = |e: usize| {
                allowed(e) && (0..4).all(|j| j == e || !allowed(j) || bounds[j].1 <= bounds[e].0)
            };
            let solved = (0..4).any(proves);
            assert_eq!(s.root_proven(), solved, "{bounds:?} mask {mask}");
            let chosen = s.played_edge().unwrap() as usize;
            assert!(allowed(chosen));
            if solved {
                assert!(proves(chosen), "{bounds:?} mask {mask} chose {chosen}");
            } else {
                // Two exact draws can tie while a third move might win.
                // Either draw is a valid keeper. An open rival with a guaranteed draw and a possible win takes precedence.
                assert!(
                    (0..4).all(|j| j == chosen
                        || !allowed(j)
                        || bounds[j].0 < bounds[chosen].1
                        || (bounds[j].0 == bounds[j].1 && bounds[j] == bounds[chosen])),
                    "{bounds:?} mask {mask} chose {chosen}"
                );
            }
            cases += 1;
            // Changing the root mask must not carry over derived proofs.
            for i in slots {
                s.store.stats.child[i] = NONE;
            }
        }
    }
    assert_eq!(cases, 26411);
}

/// Independently project each player's interval by enumerating all integral payouts that preserve the total.
fn enumerate_payoffs<const N: usize>() {
    let root = crate::search::_many_tests::Lottery::<N> {
        winner: None,
        weighted: true,
    };
    let mut search = Search::new(root, Config::default());
    let mut allocated = None;
    for round in 0..17 {
        let limits: [(f64, f64); N] = std::array::from_fn(|j| {
            let base = ((j + round) % 5) as f64 - 2.0;
            (base, base + ((round + 2 * j) % 3) as f64)
        });
        let lower: f64 = limits.iter().map(|v| v.0).sum();
        let upper: f64 = limits.iter().map(|v| v.1).sum();
        for total in (lower as i32)..=(upper as i32) {
            let mut least = [f64::INFINITY; N];
            let mut most = [f64::NEG_INFINITY; N];
            for mut code in 0..3_usize.pow(N as u32) {
                let candidate: [f64; N] = std::array::from_fn(|j| {
                    let value = limits[j].0 + (code % 3) as f64;
                    code /= 3;
                    value
                });
                if candidate.iter().sum::<f64>() != f64::from(total)
                    || candidate.iter().zip(limits).any(|(&x, (_, u))| x > u)
                {
                    continue;
                }
                for j in 0..N {
                    least[j] = least[j].min(candidate[j]);
                    most[j] = most[j].max(candidate[j]);
                }
            }
            let mut calls = 0;
            let (lo, hi, exact) = search.collect_bounds(Some(f64::from(total)), |_, p| {
                assert_eq!(calls, p);
                calls += 1;
                limits[usize::from(p)]
            });
            assert_eq!(usize::from(calls), N);
            assert_eq!((lo.0, hi.0, exact), (least, most, least == most));
            let capacity = search.buffers.boxes.capacity();
            assert_eq!(capacity, *allocated.get_or_insert(capacity));
            assert_eq!(capacity == 0, N <= 4);
        }
    }
    search.release_scratch();
    assert_eq!(search.buffers.boxes.capacity(), 0);
}

#[test]
fn constant_sum_intervals_match_all_feasible_payouts_on_both_sides_of_the_buffer_limit() {
    enumerate_payoffs::<3>();
    enumerate_payoffs::<4>();
    enumerate_payoffs::<5>();
    enumerate_payoffs::<6>();
}
