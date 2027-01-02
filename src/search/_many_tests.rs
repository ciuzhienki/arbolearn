//! Tests of `N`-player box bounds on three-player general-sum trees and graphs against exact `max^n` value sets.

use std::collections::{HashMap, HashSet};

use super::_store::NONE;
use super::*;
use crate::_testing::three::{Three, ThreeEval, ThreeHashed, maxn_values};
use crate::driver::Evaluator;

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

/// Steps `search` with packets of `k` visits, evaluating requests with `evaluator`, until it finishes.
fn drive<E: Evaluator<Three>>(search: &mut Search<Three>, evaluator: &mut E, k: u32) {
    let mut requests = Vec::new();
    let mut out = Vec::new();
    for _ in 0..200_000_u32 {
        requests.clear();
        let report = search.step(k, &mut requests);
        let batch: Vec<&Three> = requests.iter().map(|r| &r.state).collect();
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

/// Walks every node reachable from the root of `search` and checks its intervals and exactness against [`maxn_values`].
fn assert_boxes_sound(
    search: &Search<Three>,
    seed: u64,
    budget: u32,
    memo: &mut HashMap<Three, Vec<[f64; 3]>>,
) {
    let mut seen = HashSet::new();
    let mut stack = vec![(search.root, search.root_state)];
    while let Some((n, state)) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if (0..3_u8).any(|p| search.store.interval(n, p).is_some()) {
            let reference = maxn_values(&state, memo);
            assert!(
                !reference.is_empty(),
                "seed {seed}, budget {budget}, node {n}, player 0: empty maxn reference set"
            );
            for p in 0..3_u8 {
                let (lo, hi) = search.store.interval(n, p).unwrap_or_else(|| {
                    panic!("seed {seed}, budget {budget}, node {n}, player {p}: missing interval")
                });
                for v in &reference {
                    let vp = v[usize::from(p)];
                    assert!(
                        lo <= vp && vp <= hi,
                        "seed {seed}, budget {budget}, node {n}, player {p}: {vp} outside [{lo}, {hi}]"
                    );
                }
            }
            if search.store.exact(n) {
                assert_eq!(
                    reference.len(),
                    1,
                    "seed {seed}, budget {budget}, node {n}, player 0: exact node has reference set {reference:?}"
                );
                let only = reference[0];
                let value = search.store.value(n);
                for p in 0..3_u8 {
                    assert_eq!(
                        value.of(p),
                        only[usize::from(p)],
                        "seed {seed}, budget {budget}, node {n}, player {p}: exact value {} != {}",
                        value.of(p),
                        only[usize::from(p)]
                    );
                }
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

/// Runs the full budget, root-policy, evaluator, and packet-size matrix on `make_root(seed)` for `seeds`.
fn check_boxes_suite(seeds: std::ops::Range<u64>, make_root: impl Fn(u64) -> Three) {
    for seed in seeds {
        let root_state = make_root(seed);
        let mut memo = HashMap::new();
        let config = Config {
            seed,
            ..Config::default()
        };
        for budget in [32, 128, 512] {
            for root in [RootPolicy::Halving { candidates: 4 }, RootPolicy::Interior] {
                for k in [1, 4] {
                    let mut uniform = Search::new(root_state, config);
                    uniform.begin(spec(budget, root)).unwrap();
                    drive(&mut uniform, &mut ThreeEval, k);
                    assert_boxes_sound(&uniform, seed, budget, &mut memo);

                    let mut hashed = Search::new(root_state, config);
                    hashed.begin(spec(budget, root)).unwrap();
                    drive(&mut hashed, &mut ThreeHashed, k);
                    assert_boxes_sound(&hashed, seed, budget, &mut memo);
                }
            }
        }
    }
}

/// Every reachable node box on three-player trees encloses all `max^n` tie-breaking values, and exact nodes match a singleton set.
#[test]
fn boxes_contain_every_maxn_value_on_three_player_trees() {
    check_boxes_suite(0..150, |seed| Three::tree(seed, 5, 3));
}

/// Every reachable node box on three-player graphs with transpositions encloses the `max^n` reference set, and exact nodes match a singleton set.
#[test]
fn boxes_contain_every_maxn_value_on_three_player_graphs() {
    check_boxes_suite(0..150, |seed| Three::graph(seed, 5, 3));
}

/// When a three-player tree root finishes solved, its played action attains the best mover coordinate in [`maxn_values`].
#[test]
fn a_solved_three_player_root_plays_a_maxn_action() {
    let mut solved = 0_u32;
    for seed in 0..300 {
        let root = Three::tree(seed, 4, 2);
        let config = Config {
            seed,
            ..Config::default()
        };
        let mut search = Search::new(root, config);
        search.begin(spec(4096, RootPolicy::Interior)).unwrap();
        drive(&mut search, &mut ThreeEval, 1);
        let mut memo = HashMap::new();
        assert_boxes_sound(&search, seed, 4096, &mut memo);
        if search.outcome().stop_reason() == Some(StopReason::Solved) {
            solved += 1;
            let played = search
                .outcome()
                .played_action()
                .unwrap_or_else(|| panic!("seed {seed}: solved root has no played action"));
            let mover = usize::from(root.to_move());
            let root_set = maxn_values(&root, &mut memo);
            let best = root_set
                .iter()
                .map(|v| v[mover])
                .fold(f64::NEG_INFINITY, f64::max);
            let mut child = root;
            child.play(played);
            let child_set = maxn_values(&child, &mut memo);
            assert!(
                child_set.iter().any(|v| v[mover] == best),
                "seed {seed}: played action {played} leads to {child_set:?}, expected mover {mover} value {best} from {root_set:?}"
            );
        }
    }
    // Utilities in {0, 1, 2} tie often, and a box keeps every value of a child that its mover might still choose, so it loses which values of one player go with which of another: of the 300 roots, the reference settles the decision at 37, 22 of them through a single `max^n` value, and the boxes proved 22 when this test was written.
    assert!(
        solved >= 20,
        "expected at least 20 of the 300 roots to be solved, got {solved}"
    );
}

/// The mover is indifferent, but the other players disagree about the two terminals.
#[derive(Clone)]
struct Tied<const BOUNDED: bool>(Option<u8>);

impl<const BOUNDED: bool> Game for Tied<BOUNDED> {
    type Action = u8;
    type Utility = crate::game::GeneralSum<3>;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0.is_none() {
            out.extend([0, 1]);
        }
    }

    fn play(&mut self, action: u8) {
        self.0 = Some(action);
    }

    fn outcome(&self) -> Option<Self::Utility> {
        self.0
            .map(|a| crate::game::GeneralSum([0.25, 1.0 - f64::from(a), f64::from(a)]))
    }

    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        BOUNDED.then_some((
            crate::game::GeneralSum([0.0; 3]),
            crate::game::GeneralSum([1.0; 3]),
        ))
    }
}

#[test]
fn a_maximum_budget_counts_the_root_evaluation_separately() {
    let mut search = Search::new(Tied::<false>(None), Config::default());
    search
        .begin(spec(u32::MAX, RootPolicy::Halving { candidates: 2 }))
        .unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    search
        .resolve(
            requests[0].token,
            Evaluation {
                value: crate::game::GeneralSum([0.0; 3]),
                actions: &[0, 1],
                priors: &[0.5, 0.5],
            },
        )
        .unwrap();
    let first = search.step(u32::MAX, &mut requests);
    assert_eq!(first.placed, u32::MAX - 1);
    let last = search.step(1, &mut requests);
    assert_eq!(last.status, Status::Finished(StopReason::Budget));
    let result = search.outcome();
    assert_eq!(
        result.actions().iter().map(|a| a.visits).sum::<u32>(),
        u32::MAX
    );
    assert_eq!(
        result.value().of(0),
        0.25 * f64::from(u32::MAX) / (1.0 + f64::from(u32::MAX))
    );
    search
        .begin(Spec {
            statistics: Statistics::Extend,
            ..spec(u32::MAX, RootPolicy::Interior)
        })
        .unwrap();
    let extended = search.step(1, &mut requests);
    assert_eq!(extended.placed, 0);
    assert_eq!(extended.status, Status::Finished(StopReason::Budget));
    for _ in 0..2 {
        search
            .begin(Spec {
                statistics: Statistics::Keep,
                ..spec(u32::MAX, RootPolicy::Interior)
            })
            .unwrap();
        assert_eq!(search.step(u32::MAX, &mut requests).placed, u32::MAX);
    }
    let count = 3.0 * f64::from(u32::MAX);
    assert_eq!(search.outcome().value().of(0), 0.25 * count / (count + 1.0));
    let outcome = search.outcome();
    assert_eq!(outcome.action_visits(2), None);
    let (a, b) = (
        outcome.action_visits(0).unwrap(),
        outcome.action_visits(1).unwrap(),
    );
    assert_eq!(a.0 + b.0, 3 * u64::from(u32::MAX));
    assert_eq!(a.1 + b.1, u64::from(u32::MAX));
    assert_eq!(outcome.visits(), (a.0 + b.0, a.1 + b.1));
    assert_eq!(
        outcome.visit_counts().collect::<Vec<_>>(),
        [(0, a.0, a.1), (1, b.0, b.1)]
    );
    assert!(outcome.actions().iter().all(|a| a.visits == u32::MAX));
}

#[test]
fn a_tied_decision_can_be_solved_without_settling_the_other_players_values() {
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 2 }] {
        let mut search = Search::new(Tied::<true>(None), Config::default());
        search.begin(spec(64, root)).unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        search
            .resolve(
                requests[0].token,
                Evaluation {
                    value: crate::game::GeneralSum([0.0; 3]),
                    actions: &[0, 1],
                    priors: &[0.75, 0.25],
                },
            )
            .unwrap();
        for _ in 0..64 {
            if matches!(search.step(2, &mut requests).status, Status::Finished(_)) {
                break;
            }
        }
        let result = search.outcome();
        assert_eq!(result.stop_reason(), Some(StopReason::Solved));
        assert_eq!(result.proof(), None);
        assert_eq!(result.played_action(), Some(0));
        assert_eq!(result.improved_policy(), [(0, 0.75), (1, 0.25)]);
        assert_eq!(result.evaluation(), Some(crate::game::GeneralSum([0.0; 3])));
        assert_eq!(
            result.policy_value(),
            Some(crate::game::GeneralSum([0.25, 0.75, 0.25]))
        );
        assert_eq!(result.bounds(), Some((0.25, 0.25)));
        assert_eq!(result.bounds_for(1), Some((0.0, 1.0)));
        assert_eq!(result.bounds_for(3), None);
        assert_eq!(result.action_bounds(1, 2), Some((1.0, 1.0)));
        assert_eq!(result.action_bounds(0, 3), None);
        assert_eq!(result.action_bounds(2, 0), None);
    }
}

#[test]
fn a_missing_action_uses_the_mixed_value_in_original_units_for_each_player() {
    use crate::game::GeneralSum;
    let mut config = Config {
        transform: Transform::Gumbel,
        ..Config::default()
    };
    config.sigma.c_scale = 0.0;
    let mut search = Search::new(Tied::<true>(None), config);
    search.begin(spec(1, RootPolicy::Interior)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    assert_eq!(search.outcome().evaluation(), None);
    assert_eq!(search.outcome().policy_value(), None);
    let evaluation = GeneralSum([0.5, 0.0, 0.0]);
    search
        .resolve(
            requests[0].token,
            Evaluation {
                value: evaluation,
                actions: &[0, 1],
                priors: &[0.75, 0.25],
            },
        )
        .unwrap();
    assert_eq!(search.outcome().policy_value(), Some(evaluation));
    search.step(1, &mut requests);
    let result = search.outcome();
    assert_eq!(result.evaluation(), Some(evaluation));
    assert_eq!(result.actions()[1].value, None);
    assert_eq!(result.value(), GeneralSum([0.375, 0.5, 0.0]));
    assert_eq!(
        result.policy_value(),
        Some(GeneralSum([0.28125, 0.875, 0.0]))
    );
    search
        .begin(Spec {
            exclude: vec![0, 1],
            ..spec(1, RootPolicy::Interior)
        })
        .unwrap();
    assert_eq!(search.outcome().policy_value(), None);
}

/// One unit goes to one of N players. Exact payouts have a constant sum even though their expectations need not be representable as floats.
#[derive(Clone)]
pub(super) struct Lottery<const N: usize> {
    pub(super) winner: Option<u8>,
    pub(super) weighted: bool,
}

impl<const N: usize> Game for Lottery<N> {
    type Action = u8;
    type Utility = crate::game::GeneralSum<N>;

    fn to_move(&self) -> u8 {
        panic!("nature draws the winner")
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.winner.is_none() {
            out.extend(0..Self::Utility::PLAYERS);
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.winner.is_some() {
            return false;
        }
        for p in 0..Self::Utility::PLAYERS {
            let weight = if self.weighted {
                1.0 + f64::from(p)
            } else {
                1.0
            };
            out.push((p, weight));
        }
        true
    }

    fn play(&mut self, winner: u8) {
        self.winner = Some(winner);
    }

    fn outcome(&self) -> Option<Self::Utility> {
        self.winner
            .map(|w| Self::Utility::from_coordinates(|p| f64::from(p == w)))
    }

    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        Some((
            crate::game::GeneralSum([0.0; N]),
            crate::game::GeneralSum([1.0; N]),
        ))
    }

    fn constant_sum(&self) -> Option<f64> {
        Some(1.0)
    }
}

fn check_lottery<const N: usize>() {
    for weighted in [false, true] {
        for packet in [1, 3, 16] {
            let root = Lottery::<N> {
                winner: None,
                weighted,
            };
            let mut search = Search::new(root, Config::default());
            search.begin(spec(64, RootPolicy::Interior)).unwrap();
            for _ in 0..64 {
                if matches!(
                    search.step(packet, &mut Vec::new()).status,
                    Status::Finished(_)
                ) {
                    break;
                }
            }
            let result = search.outcome();
            assert_eq!(
                result.stop_reason(),
                Some(StopReason::Solved),
                "N={N}, weighted={weighted}, packet={packet}"
            );
            for p in 0..N as u8 {
                let want = if weighted {
                    2.0 * (1.0 + f64::from(p)) / (N * (N + 1)) as f64
                } else {
                    1.0 / N as f64
                };
                let (lo, hi) = result.bounds_for(p).unwrap();
                assert_eq!(lo, hi);
                assert!((lo - want).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn rounded_chance_values_keep_a_consistent_constant_sum_box() {
    check_lottery::<3>();
    check_lottery::<5>();
    check_lottery::<7>();
    check_lottery::<13>();
}
