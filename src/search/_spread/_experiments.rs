//! The experiments on the variance statistics: the lower confidence bound for the played action (`docs/open-questions.md`), and how well the standard error covers the error of values in a game of chance. Run them in release mode:
//!
//! `cargo test --release -- --ignored --nocapture experiment_`

use std::sync::OnceLock;

use crate::_testing::endgame::{Endgame, Heuristic, Rollouts, positions};
use crate::_testing::othello::Othello;
use crate::driver::Evaluator;
use crate::rng::Rng;
use crate::search::_experiments::sign_test;
use crate::search::_tests::run;
use crate::search::*;

/// The confidence level of the bound and the share of the visits of the most visited move below which a move is not considered, the defaults of KataGo.
const LEVEL: f64 = 5.0;
const SHARE: f64 = 0.15;

/// The positions of the test, which no earlier run has seen.
fn endgames() -> &'static [Endgame] {
    static CELL: OnceLock<Vec<Endgame>> = OnceLock::new();
    CELL.get_or_init(|| positions(1000, 14, 5))
}

/// The moves that the two rules choose from one search with PUCT at every node: the most completed visits, and the best lower bound among the moves with enough of them.
fn choose<E: Evaluator<Othello>>(
    e: &Endgame,
    seed: u64,
    budget: u32,
    evaluator: &mut E,
) -> (u8, u8) {
    let mut search = Search::new(
        e.position,
        Config {
            seed,
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            variance: true,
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
    run(&mut search, 1, evaluator);
    let played = search.outcome().played_action().unwrap();
    // The option of the library plays what the rule of the test computes from the statistics of the actions.
    search.config.lower_bound = Some(LowerBound::default());
    assert_eq!(
        search.outcome().played_action(),
        Some(bound_rule(&search, played))
    );
    (played, bound_rule(&search, played))
}

/// The action with the best lower bound among those with enough visits, ties to the first in stored order, computed from the statistics that a caller reads, or `played` when the visit leader lacks an error estimate.
fn bound_rule(search: &Search<Othello>, played: u8) -> u8 {
    let outcome = search.outcome();
    let actions = outcome.actions();
    let most = actions.iter().map(|a| a.visits).max().unwrap();
    let mover = search.root_state().to_move();
    if !actions
        .iter()
        .any(|a| a.action == played && a.spread.and_then(|s| s.error).is_some())
    {
        return played;
    }
    let bound = actions
        .iter()
        .filter(|a| f64::from(a.visits) >= SHARE * f64::from(most))
        .filter_map(|a| Some((a.action, a.value?.of(mover) - LEVEL * a.spread?.error?)))
        .fold(None, |best: Option<(u8, f64)>, (a, b)| match best {
            Some((_, bb)) if bb >= b => best,
            _ => Some((a, b)),
        });
    bound.map_or(played, |b| b.0)
}

#[test]
fn the_lower_bound_choice_matches_the_public_action_statistics() {
    for (seed, game) in positions(8, 5, 7).iter().enumerate() {
        for budget in [1, 64] {
            let (most, bound) = choose(game, seed as u64, budget, &mut Heuristic);
            assert!(game.moves.iter().any(|&(mv, _)| mv == bound));
            if budget == 1 {
                // No move has a standard error yet.
                assert_eq!(bound, most);
            }
        }
    }
}

/// Compares the two rules on the same searches, by the protocol of `docs/open-questions.md`, "Lower Confidence Bound for the Played Action".
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_lower_confidence_bound() {
    let games = endgames();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for rollouts in [true, false] {
        for budget in [256, 1024] {
            let results: Vec<(bool, bool)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        scope.spawn(move || {
                            let mine = games.iter().enumerate().skip(t).step_by(threads);
                            mine.map(|(i, e)| {
                                let (visits, bound) = if rollouts {
                                    let rng = Rng::new(0x5eed ^ i as u64);
                                    choose(e, i as u64, budget, &mut Rollouts { rng, playouts: 1 })
                                } else {
                                    choose(e, i as u64, budget, &mut Heuristic)
                                };
                                (e.optimal(visits), e.optimal(bound))
                            })
                            .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            });
            let count = |f: fn(&(bool, bool)) -> bool| results.iter().filter(|r| f(r)).count();
            let (gained, lost) = (count(|r| !r.0 && r.1), count(|r| r.0 && !r.1));
            println!(
                "{} N {budget:>4} | most visits {} bound {} of {} | bound alone {gained}, visits alone {lost}, p {:.4}",
                if rollouts { "playout  " } else { "heuristic" },
                count(|r| r.0),
                count(|r| r.1),
                results.len(),
                sign_test(gained, lost)
            );
        }
    }
}
