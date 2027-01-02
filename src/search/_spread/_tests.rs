//! Tests of the variance statistics against the returns that a search gathered, enumerated one by one, and against the exact variance of proven play.

use std::hash::{DefaultHasher, Hash, Hasher};

use crate::_testing::legal;
use crate::_testing::paid::{Paid, PaidZeroSum};
use crate::driver::{Evaluated, Evaluator};
use crate::game::{GeneralSum, Player, ZeroSum};
use crate::search::_store::{Kind, NONE};
use crate::search::_tests::run;
use crate::search::*;

/// An evaluator whose values scatter in `[-1, 1]`, one per player, hashed from the state, with uniform priors.
struct Scattered;

impl Scattered {
    /// The value of `state` for player `p`.
    fn value(state: &impl Hash, p: usize) -> f64 {
        let mut hasher = DefaultHasher::new();
        (state, p).hash(&mut hasher);
        2.0 * (hasher.finish() >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
    }
}

impl<const N: usize> Evaluator<Paid<N>> for Scattered {
    fn evaluate(&mut self, batch: &[&Paid<N>], out: &mut Vec<Evaluated<u8, GeneralSum<N>>>) {
        out.extend(batch.iter().map(|&state| {
            let actions = legal(state);
            Evaluated {
                value: GeneralSum(std::array::from_fn(|p| Self::value(state, p))),
                priors: vec![1.0; actions.len()],
                actions,
            }
        }));
    }
}

impl Evaluator<PaidZeroSum> for Scattered {
    fn evaluate(&mut self, batch: &[&PaidZeroSum], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        out.extend(batch.iter().map(|&state| {
            let actions = legal(state);
            Evaluated {
                value: ZeroSum(Self::value(state, 0)),
                priors: vec![1.0; actions.len()],
                actions,
            }
        }));
    }
}

/// The returns for player `p` that the value of `node` averages, each with its weight, the weights summing to one: at a decision node its evaluation and the returns of every visited edge, by visits; at a chance node those of every visited outcome, by probability, and the afterstate value with the weight of one visit. A proven decision node has those of the edge that proves it.
fn returns<G: Game>(search: &Search<G>, node: u32, p: Player) -> Vec<(f64, f64)> {
    let store = &search.store;
    let info = store.node(node).unwrap();
    if info.kind == Kind::Terminal {
        return vec![(1.0, info.eval.of(p))];
    }
    let exact = store.exact(node);
    let chance = search.is_chance(node);
    // In these paid trees every discount is positive and no external
    // solver supplies certificates. A proven move must have a witness.
    let proof = (exact && !chance).then(|| store.bound(node).unwrap().proof_edge);
    assert_ne!(proof, Some(NONE), "missing proof move at node {node}");
    let mut groups: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
    for i in store.touched(node) {
        let (edge, visits, child) = (
            store.stats.edge[i],
            store.stats.visits[i],
            store.stats.child[i],
        );
        let weight = if chance {
            store.probability(node, edge)
        } else if let Some(chosen) = proof {
            f64::from(chosen == edge)
        } else {
            visits as f64
        };
        if weight <= 0.0 || child == NONE || (visits == 0 && !exact) {
            continue;
        }
        let (r, g) = store.reward(i);
        let below = returns(search, child, p);
        // Round each edge once, independently of the cached mean.
        let moved = below.into_iter().map(|(w, x)| (w, g.mul_add(x, r.of(p))));
        groups.push((weight, moved.collect()));
    }
    if chance && !exact {
        let mass: f64 = groups.iter().map(|g| g.0).sum();
        let visits: u64 = store.touched(node).map(|i| store.stats.visits[i]).sum();
        for group in &mut groups {
            group.0 *= visits as f64 / mass;
        }
    }
    if !exact && (info.afterstate || !chance) {
        groups.push((1.0, vec![(1.0, info.eval.of(p))]));
    }
    let total: f64 = groups.iter().map(|g| g.0).sum();
    groups
        .into_iter()
        .flat_map(|(weight, below)| below.into_iter().map(move |(w, x)| (w * weight / total, x)))
        .collect()
}

/// The mean and the variance of weighted returns.
fn moments(returns: &[(f64, f64)]) -> (f64, f64) {
    let mean: f64 = returns.iter().map(|(w, x)| w * x).sum();
    let variance = returns
        .iter()
        .map(|(w, x)| w * (x - mean) * (x - mean))
        .sum();
    (mean, variance)
}

/// Searches `root`, with the bounds of its range or without any, and checks the variance of every node with visits against its enumerated returns: the noise and the luck sum to it, there is no luck without chance, and no noise in a proven value. Returns the number of nodes and of proven ones that it checked.
fn check<G: Game>(
    root: &G,
    config: Config,
    bounded: bool,
    (budget, k): (u32, u32),
    chance: bool,
) -> (u32, u32)
where
    Scattered: Evaluator<G>,
{
    let mut search = Search::new(root.clone(), config);
    if !bounded {
        search.store.range = None;
    }
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    run(&mut search, k, &mut Scattered);
    let (mut checked, mut proven) = (0, 0);
    for node in 0..u32::try_from(search.store.nodes.len()).unwrap() {
        if search.store.visits_in_search(node) == 0 {
            continue;
        }
        checked += 1;
        let exact = search.store.exact(node);
        proven += u32::from(exact);
        for p in 0..G::Utility::PLAYERS {
            let samples = returns(&search, node, p);
            let (mean, variance) = moments(&samples);
            let (value, parts) = (search.store.value(node).of(p), search.store.spread(node, p));
            let label = format!("{config:?}, budget {budget}, k {k}, node {node}, player {p}");
            let mass: f64 = samples.iter().map(|(w, _)| w).sum();
            assert!((mass - 1.).abs() < 1e-12, "{label}: mass {mass}");
            if exact && !chance {
                assert_eq!(samples.as_slice(), &[(1., value)], "{label}");
            }
            assert!(
                (value - mean).abs() < 1e-9,
                "{label}: value {value}, mean {mean}"
            );
            assert!(
                (parts.noise + parts.luck - variance).abs() < 1e-9,
                "{label}: {parts:?} against {variance}"
            );
            assert!(
                parts.noise >= 0.0 && parts.luck >= 0.0,
                "{label}: {parts:?}"
            );
            assert!(chance || parts.luck == 0.0, "{label}: {parts:?}");
            assert!(!exact || parts.noise == 0.0, "{label}: {parts:?}");
        }
    }
    (checked, proven)
}

#[test]
fn noise_and_luck_sum_to_the_variance_of_the_returns() {
    let (mut checked, mut proven) = (0, 0);
    for seed in 0..12 {
        for (chance, afterstates) in [(false, false), (true, false), (true, true)] {
            for bounded in [false, true] {
                for budget in [1, 7, 150] {
                    for k in [1, 4] {
                        let config = Config {
                            seed,
                            afterstates,
                            variance: true,
                            ..Config::default()
                        };
                        let run = (budget, k);
                        for (nodes, exact) in [
                            check(
                                &Paid::<1>::new(seed, 4, 3, chance),
                                config,
                                bounded,
                                run,
                                chance,
                            ),
                            check(
                                &Paid::<3>::new(seed, 4, 3, chance),
                                config,
                                bounded,
                                run,
                                chance,
                            ),
                            check(
                                &PaidZeroSum::new(seed, 4, 3, chance),
                                config,
                                bounded,
                                run,
                                chance,
                            ),
                        ] {
                            checked += nodes;
                            proven += exact;
                        }
                    }
                }
            }
        }
    }
    assert!(
        proven > 1000 && checked > 5 * proven / 2,
        "{proven} of {checked}"
    );
}

/// The variance statistics change neither values nor visits, a reset forgets them but for proven values, and a kept tree keeps them.
#[test]
fn variance_statistics_change_nothing_else_and_follow_reuse() {
    for seed in 0..10 {
        let root = PaidZeroSum::new(seed, 4, 3, true);
        let searches = [false, true].map(|variance| {
            let config = Config {
                seed,
                variance,
                ..Config::default()
            };
            let mut search = Search::new(root, config);
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    ..Spec::halving(60)
                })
                .unwrap();
            run(&mut search, 1, &mut Scattered);
            search
        });
        let [plain, mut kept] = searches;
        assert!(plain.outcome().spread(0).is_none());
        for (a, b) in plain
            .outcome()
            .actions()
            .iter()
            .zip(kept.outcome().actions())
        {
            assert_eq!((a.visits, a.value, a.spread), (b.visits, b.value, None));
            assert_eq!(b.spread.is_some(), b.value.is_some());
        }
        let Some(stat) = kept
            .outcome()
            .actions()
            .into_iter()
            .filter(|a| a.value.is_some())
            .max_by_key(|a| a.visits)
        else {
            continue;
        };
        kept.advance(stat.action).unwrap();
        let (before, after) = (stat.spread.unwrap(), kept.outcome().spread(0).unwrap());
        let g = root.reward(stat.action).1;
        assert!((before.noise - g * g * after.noise).abs() < 1e-12);
        assert!((before.luck - g * g * after.luck).abs() < 1e-12);
        assert_eq!(before.error.is_some(), after.error.is_some());
        kept.store.reset_statistics();
        for node in 0..u32::try_from(kept.store.nodes.len()).unwrap() {
            let parts = kept.store.spread(node, 0);
            assert!(kept.store.exact(node) || (parts.noise, parts.luck) == (0.0, 0.0));
        }
    }
}

#[test]
fn adaptive_penalty_stays_finite_and_admits_more_actions_as_the_budget_grows() {
    let mut prev = LowerBound::adaptive(0);
    assert_eq!((prev.level, prev.share), (0.0, 1.0));
    for budget in [1, 2, 16, 64, 1024, u32::MAX] {
        let next = LowerBound::adaptive(budget);
        assert!(next.level.is_finite() && next.level >= prev.level);
        assert!(next.share > 0.0 && next.share <= prev.share);
        prev = next;
    }
    let rule = LowerBound::adaptive(256);
    assert_eq!(rule.share, 1.0 / 16.0);
    assert!((rule.level.powi(2) - 2.0 * 256.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn the_lower_bound_respects_an_opponents_proven_reply() {
    // Player one can force a draw on the left. The other reply and the entire right subtree are still open after four root visits.
    #[derive(Clone, Default)]
    struct Reply(Vec<u8>);

    impl Game for Reply {
        type Action = u8;
        type Utility = ZeroSum;
        fn to_move(&self) -> Player {
            u8::from(self.0.len() == 1)
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if self.outcome().is_none() {
                out.extend([0, 1]);
            }
        }
        fn play(&mut self, action: u8) {
            self.0.push(action);
        }
        fn outcome(&self) -> Option<ZeroSum> {
            (self.0 == [0, 0] || self.0.len() == 3).then_some(ZeroSum(0.))
        }
        fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
            Some((ZeroSum(-1.), ZeroSum(1.)))
        }
    }

    let mut search = Search::new(
        Reply::default(),
        Config {
            interior: Interior::Uct { c: 4. },
            lower_bound: Some(LowerBound {
                level: 0.1,
                share: 0.5,
            }),
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(4)
        })
        .unwrap();
    let mut requests = Vec::new();
    while search.outcome().stop_reason().is_none() {
        search.step(1, &mut requests);
        for req in requests.drain(..) {
            let value = if req.state.0.starts_with(&[0]) {
                1.
            } else {
                0.25
            };
            search
                .resolve(
                    req.token,
                    Evaluation {
                        value: ZeroSum(value),
                        actions: &[0, 1],
                        priors: &[1., 1.],
                    },
                )
                .unwrap();
        }
    }
    let outcome = search.outcome();
    let actions = outcome.actions();
    assert_eq!((actions[0].visits, actions[1].visits), (2, 2));
    assert_eq!(actions[0].bounds, Some((-1., 0.)));
    assert_eq!(actions[0].value, Some(ZeroSum(0.)));
    assert_eq!(actions[1].value, Some(ZeroSum(0.25)));
    assert_eq!(outcome.played_action(), Some(1));
}

/// Both index rules compare lower bounds among actions with enough visits, falling back to the most visited when no bound qualifies.
#[test]
fn the_lower_bound_plays_the_best_bound_among_visited_actions() {
    check_lower_bound(Interior::Puct {
        c: 1.25,
        fpu: 0.2,
        loss: None,
    });
    check_lower_bound(Interior::Uct { c: 1.4 });
}

fn check_lower_bound(interior: Interior) {
    let mut changed = 0;
    for seed in 0..200 {
        let config = Config {
            seed,
            interior,
            ..Config::default()
        };
        let mut search = Search::new(PaidZeroSum::new(seed, 4, 8, seed % 2 == 0), config);
        search.store.range = None;
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                ..Spec::halving(100)
            })
            .unwrap();
        run(&mut search, 1, &mut Scattered);
        let most = search.outcome().played_action();
        search.config.lower_bound = Some(LowerBound::default());
        search.store.variance = true;
        for node in 0..u32::try_from(search.store.nodes.len()).unwrap() {
            if search.store.visits_in_search(node) > 0 {
                search.refresh_spread(node);
            }
        }
        let actions = search.outcome().actions();
        let top = actions.iter().map(|a| a.visits).max().unwrap();
        let comparable = actions
            .iter()
            .any(|a| Some(a.action) == most && a.spread.and_then(|s| s.error).is_some());
        let want = actions
            .iter()
            .filter(|a| comparable && f64::from(a.visits) >= 0.15 * f64::from(top))
            .filter_map(|a| Some((a.action, a.value?.of(0) - 5.0 * a.spread?.error?)))
            .fold(None, |best: Option<(u8, f64)>, (a, b)| match best {
                Some((_, bb)) if bb >= b => best,
                _ => Some((a, b)),
            })
            .map_or(most, |b| Some(b.0));
        assert_eq!(search.outcome().played_action(), want, "seed {seed}");
        changed += usize::from(want != most);
    }
    assert!(changed > 0, "{changed}");
}
