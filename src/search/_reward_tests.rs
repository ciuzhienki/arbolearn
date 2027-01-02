//! Tests of edge rewards and discounts on one-player, three-player, and zero-sum trees with and without chance plies.

use std::collections::HashSet;

use super::_store::NONE;
use super::_tests::run;
use super::*;
use crate::_testing::paid::{Paid, PaidEval, PaidZeroSum, exact_value};
use crate::driver::Evaluator;

#[test]
fn a_zero_discount_proves_the_edge_without_proving_its_child() {
    use crate::_testing::Uniform;
    use crate::game::ZeroSum;

    #[derive(Clone)]
    struct PaidNow {
        chance: bool,
        depth: u8,
    }

    impl Game for PaidNow {
        type Action = u8;
        type Utility = ZeroSum;
        const REWARDS: bool = true;

        fn to_move(&self) -> u8 {
            0
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if self.depth < 2 {
                out.extend([0, 1]);
            }
        }
        fn play(&mut self, _: u8) {
            self.depth += 1;
        }
        fn outcome(&self) -> Option<ZeroSum> {
            (self.depth == 2).then_some(ZeroSum(0.))
        }
        fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
            if self.depth == 0 && self.chance {
                out.extend([(0, 3.), (1, 1.)]);
                return true;
            }
            false
        }
        fn reward(&self, action: u8) -> (ZeroSum, f64) {
            if self.depth == 0 {
                (ZeroSum(f64::from(action == 0)), 0.)
            } else {
                (ZeroSum(0.), 1.)
            }
        }
        fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
            Some((ZeroSum(-1.), ZeroSum(1.)))
        }
    }

    for chance in [false, true] {
        let mut search = Search::new(
            PaidNow { chance, depth: 0 },
            Config {
                variance: true,
                ..Config::default()
            },
        );
        search.begin(spec(8, RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut Uniform);
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
        // Reset removes the samples. A known immediate reward still fixes the target.
        search.begin(spec(0, RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut Uniform);
        let result = search.outcome();
        let target = if chance { 0.75 } else { 1.0 };
        assert_eq!(result.policy_value(), Some(ZeroSum(target)));
        assert_eq!(result.proof(), Some(1));
        let edge = &result.actions()[0];
        assert_eq!(edge.value, Some(ZeroSum(1.)));
        assert_eq!(edge.visits, 0);
        assert_eq!(edge.proof, Some(0));
        assert_eq!(edge.spread.unwrap().error, Some(0.));
        let view = result
            .root_node()
            .touched_edges()
            .find(|e| e.action == edge.action)
            .unwrap();
        assert_eq!(view.value(), edge.value);
        assert_eq!(view.bounds_for(0), edge.bounds);
        assert_eq!(view.bounds_for(1), Some((-1., -1.)));
        assert_eq!(view.bounds_for(2), None);
        assert_eq!(view.proof(), Some(0));
        let child = view.child.unwrap();
        assert_eq!(child.proof(), None);
        assert_eq!(child.value(), Some(ZeroSum(0.)));
        assert_eq!(child.bounds_for(0), Some((-1., 1.)));
        search.advance(0).unwrap();
        assert_eq!(search.outcome().proof(), None);
    }
}

/// Floating-point tolerance for discounted bound and value comparisons.
const TOL: f64 = 1e-9;

/// Builds deterministic search inputs with `budget`, `root`, zero Gumbel noise, and reset statistics.
fn spec<A>(budget: u32, root: RootPolicy) -> Spec<A> {
    Spec {
        budget: Some(budget),
        root,
        noise: Noise::Zero,
        exclude: Vec::new(),
        statistics: Statistics::Reset,
    }
}

/// Walks every node reachable from the root of `search` and checks its intervals and exact values against the values that `exact` gives.
pub(super) fn assert_values_bounded<G: Game>(
    search: &Search<G>,
    mut exact: impl FnMut(&G) -> G::Utility,
    label: &str,
) {
    let mut seen = HashSet::new();
    let mut stack = vec![(search.root, search.root_state.clone())];
    while let Some((n, state)) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if (0..G::Utility::PLAYERS).any(|p| search.store.interval(n, p).is_some()) {
            let exact = exact(&state);
            for p in 0..G::Utility::PLAYERS {
                let (lo, hi) = search
                    .store
                    .interval(n, p)
                    .unwrap_or_else(|| panic!("{label}, node {n}, player {p}: missing interval"));
                let vp = exact.of(p);
                assert!(
                    lo - TOL <= vp && vp <= hi + TOL,
                    "{label}, node {n}, player {p}: {vp} outside [{lo}, {hi}]"
                );
            }
            if search.store.exact(n) {
                let value = search.store.value(n);
                for p in 0..G::Utility::PLAYERS {
                    let got = value.of(p);
                    let want = exact.of(p);
                    assert!(
                        (got - want).abs() <= TOL,
                        "{label}, node {n}, player {p}: exact value {got} != {want}"
                    );
                }
            }
        }
        for i in search.store.touched(n) {
            let (edge, child) = (search.store.stats.edge[i], search.store.stats.child[i]);
            if child == NONE {
                continue;
            }
            let mut next = state.clone();
            next.play(search.store.action(n, edge).unwrap());
            stack.push((child, next));
        }
    }
}

/// Runs the chance, seed, budget, root-policy, and packet-size matrix on `make_root(seed, chance)`.
fn check_boxes_for<G: Game>(name: &str, make_root: impl Fn(u64, bool) -> G)
where
    PaidEval: Evaluator<G>,
{
    for chance in [false, true] {
        for seed in 0..60 {
            let root_state = make_root(seed, chance);
            let config = Config {
                seed,
                ..Config::default()
            };
            for budget in [32, 256] {
                for root in [RootPolicy::Halving { candidates: 4 }, RootPolicy::Interior] {
                    for k in [1, 4] {
                        let mut search = Search::new(root_state.clone(), config);
                        search.begin(spec(budget, root)).unwrap();
                        run(&mut search, k, &mut PaidEval);
                        let label = format!(
                            "{name}, chance {chance}, seed {seed}, budget {budget}, root {root:?}, k {k}"
                        );
                        assert_values_bounded(&search, exact_value, &label);
                    }
                }
            }
        }
    }
}

/// Runs high-budget interior searches on `make_root(seed, chance)` and returns how many ended with an exact root, whose value must be the exact one, and how many solved the decision, whose played action must be best for the mover.
fn count_solved_for<G: Game>(name: &str, make_root: impl Fn(u64, bool) -> G) -> (u32, u32)
where
    PaidEval: Evaluator<G>,
{
    let (mut exact, mut solved) = (0_u32, 0_u32);
    for chance in [false, true] {
        for seed in 0..60 {
            let root = make_root(seed, chance);
            let config = Config {
                seed,
                ..Config::default()
            };
            let mut search = Search::new(root.clone(), config);
            search.begin(spec(20_000, RootPolicy::Interior)).unwrap();
            run(&mut search, 1, &mut PaidEval);
            let label = format!("{name}, chance {chance}, seed {seed}");
            assert_values_bounded(&search, exact_value, &label);
            let outcome = search.outcome();
            let want = exact_value(&root);
            // A decision proven by pruning leaves the root box open, so only an exact root reports the exact value.
            if search.store.exact(search.root) {
                exact += 1;
                let got = outcome.value();
                for p in 0..G::Utility::PLAYERS {
                    assert!(
                        (got.of(p) - want.of(p)).abs() <= TOL,
                        "{label}, player {p}: outcome value {} != exact {}",
                        got.of(p),
                        want.of(p)
                    );
                }
            }
            if outcome.stop_reason() == Some(StopReason::Solved)
                && let Some(action) = outcome.played_action()
            {
                solved += 1;
                let mover = root.to_move();
                let (r, g) = root.reward(action);
                let mut child = root.clone();
                child.play(action);
                let q = r.plus_scaled(exact_value(&child), g);
                assert!(
                    (q.of(mover) - want.of(mover)).abs() <= TOL,
                    "{label}: played {action:?} worth {} to the mover, best {}",
                    q.of(mover),
                    want.of(mover)
                );
            }
        }
    }
    (exact, solved)
}

/// Every reachable node box on discounted one-player, three-player, and zero-sum trees encloses the exact value, with and without chance.
#[test]
fn boxes_contain_exact_discounted_values() {
    check_boxes_for("Paid<1>", |seed, chance| Paid::<1>::new(seed, 4, 3, chance));
    check_boxes_for("Paid<3>", |seed, chance| Paid::<3>::new(seed, 4, 3, chance));
    check_boxes_for("PaidZeroSum", |seed, chance| {
        PaidZeroSum::new(seed, 4, 3, chance)
    });
}

/// High-budget searches on small binary trees reach the exact discounted root value whenever they solve or close the root box.
#[test]
fn solved_searches_reach_the_exact_discounted_value() {
    for (name, (exact, solved)) in [
        (
            "Paid<1>",
            count_solved_for("Paid<1>", |seed, chance| Paid::<1>::new(seed, 3, 2, chance)),
        ),
        (
            "Paid<3>",
            count_solved_for("Paid<3>", |seed, chance| Paid::<3>::new(seed, 3, 2, chance)),
        ),
        (
            "PaidZeroSum",
            count_solved_for("PaidZeroSum", |seed, chance| {
                PaidZeroSum::new(seed, 3, 2, chance)
            }),
        ),
    ] {
        println!("{name}: {exact} exact roots and {solved} solved decisions of 120");
        assert!(
            exact >= 1 && solved >= 1,
            "{name}: {exact} exact, {solved} solved"
        );
    }
}

/// A tree kept by `advance` keeps the constant sum and the rewards of its edges, and its boxes stay sound for the next search.
#[test]
fn a_kept_tree_keeps_the_sum_and_the_rewards() {
    for seed in 0..20 {
        let root = PaidZeroSum::new(seed, 4, 3, seed % 2 == 0);
        let mut search = Search::new(
            root,
            Config {
                seed,
                ..Config::default()
            },
        );
        search.begin(spec(256, RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut PaidEval);
        let Some(action) = search.outcome().played_action() else {
            continue;
        };
        search.advance(action).unwrap();
        assert_eq!((search.store.sum, search.store.rewards), (Some(0.0), true));
        search
            .begin(Spec {
                statistics: Statistics::Keep,
                ..spec(256, RootPolicy::Interior)
            })
            .unwrap();
        run(&mut search, 1, &mut PaidEval);
        assert_values_bounded(&search, exact_value, &format!("kept tree, seed {seed}"));
    }
}

/// Finite-horizon Ståhl-Rubinstein bargaining exercises a two-player general-sum DAG with discounted edge rewards and indifferent ties.
#[test]
fn bargaining_boxes_contain_every_subgame_perfect_payoff() {
    use std::collections::HashMap;

    use crate::_testing::bargaining::{Bargaining, BargainingUniform, spe_values};

    let mut memo = HashMap::new();
    for (pie, rounds, discount) in [(4, 2, 0.5), (4, 3, 0.5), (6, 2, 0.75)] {
        let root = Bargaining::new(pie, rounds, discount);
        for k in [1, 4] {
            let mut search = Search::new(root, Config::default());
            assert_eq!((search.store.sum, search.store.rewards), (None, true));
            search.begin(spec(2048, RootPolicy::Interior)).unwrap();
            run(&mut search, k, &mut BargainingUniform);
            let mut seen = HashSet::new();
            let mut stack = vec![(search.root, search.root_state)];
            while let Some((n, state)) = stack.pop() {
                if !seen.insert(n) {
                    continue;
                }
                let reference = spe_values(&state, &mut memo);
                for p in 0..2_u8 {
                    let Some((lo, hi)) = search.store.interval(n, p) else {
                        continue;
                    };
                    for v in &reference {
                        let vp = v[usize::from(p)];
                        assert!(
                            lo - TOL <= vp && vp <= hi + TOL,
                            "pie {pie}, rounds {rounds}, discount {discount}, k {k}, node {n}, player {p}: {vp} outside [{lo}, {hi}]"
                        );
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
    }
}
