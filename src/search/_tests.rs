//! Tests of the search against a plain sequential reference and against exact game values.

use super::_reference::reference;
use super::*;
use crate::_testing::othello::Othello;
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Hashed, Tree, Uniform};
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;
use std::hash::Hash;

/// Runs one search to the end with packets of `k`, resolving requests in reverse order to exercise results out of order.
pub(super) fn run<G: Game, E: Evaluator<G>>(search: &mut Search<G>, k: u32, evaluator: &mut E) {
    let mut requests = Vec::new();
    let mut out = Vec::new();
    for _ in 0..100_000 {
        requests.clear();
        let report = search.step(k, &mut requests);
        let batch: Vec<&G> = requests.iter().map(|r| &r.state).collect();
        out.clear();
        evaluator.evaluate(&batch, &mut out);
        for (r, e) in requests.iter().zip(&out).rev() {
            search.resolve(r.token, e.as_evaluation()).unwrap();
        }
        if matches!(report.status, Status::Finished(_)) {
            return;
        }
    }
    panic!("the search did not finish");
}

#[test]
fn a_search_that_masks_every_action_can_restart_without_the_mask() {
    let game = Othello::new();
    let mut search = Search::new(game, Config::default());
    search
        .begin(Spec {
            exclude: crate::_testing::legal(&game),
            ..Spec::halving(8)
        })
        .unwrap();
    run(&mut search, 1, &mut Hashed);
    let out = search.outcome();
    assert_eq!(out.stop_reason(), Some(StopReason::EmptySupport));
    assert_eq!(out.played_action(), None);
    assert_eq!(out.policy_value(), None);
    assert_eq!(out.visits(), (0, 0));

    search.begin(Spec::halving(8)).unwrap();
    run(&mut search, 1, &mut Hashed);
    assert!(search.outcome().played_action().is_some());
}

pub(super) fn root_visits<G: Game>(search: &Search<G>) -> Vec<u32> {
    search
        .outcome()
        .actions()
        .iter()
        .map(|a| a.visits)
        .collect()
}

#[test]
fn single_visits_match_the_sequential_reference() {
    fn compare<G: Game<Utility = ZeroSum> + Hash + Copy>(
        game: G,
        candidates: u32,
        budget: u32,
        config: Config,
    ) {
        let mut search = Search::new(game, config);
        search
            .begin(Spec {
                root: RootPolicy::Halving { candidates },
                ..Spec::halving(budget)
            })
            .unwrap();
        run(&mut search, 1, &mut Hashed);
        let (visits, played, value) = reference(&game, budget, candidates, config, &mut Hashed);
        let case = format!("{config:?}, candidates {candidates}, budget {budget}");
        assert_eq!(root_visits(&search), visits, "{case}");
        let actions = search.outcome().actions();
        assert_eq!(
            search.outcome().played_action(),
            Some(actions[played].action),
            "{case}"
        );
        assert!((search.outcome().value().0 - value).abs() < 1e-9, "{case}");
    }
    for transform in [Transform::Gumbel, Transform::Standardized] {
        for reconsider in [false, true] {
            for seed in 0..6 {
                let config = Config {
                    seed,
                    transform,
                    reconsider,
                    ..Config::default()
                };
                for budget in [1, 7, 32, 100] {
                    compare(Tree(Othello::new()), 4, budget, config);
                }
                for width in [3, 5, 7, 9] {
                    for budget in [width + 2, 17, 48] {
                        compare(Tree(TicTacToe::default()), width, budget, config);
                    }
                }
            }
        }
    }
}

#[test]
fn packets_spend_the_budget_exactly_without_duplicate_requests() {
    for k in [2, 5, 16, 64] {
        let mut search = Search::new(
            Othello::new(),
            Config {
                seed: 3,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(300)
            })
            .unwrap();
        let mut requests = Vec::new();
        let mut out = Vec::new();
        loop {
            requests.clear();
            let report = search.step(k, &mut requests);
            assert!(report.placed <= k);
            let states: std::collections::HashSet<_> = requests.iter().map(|r| r.state).collect();
            assert_eq!(
                states.len(),
                requests.len(),
                "a state was requested twice in one packet"
            );
            let batch: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
            out.clear();
            Hashed.evaluate(&batch, &mut out);
            for (r, e) in requests.iter().zip(&out) {
                search.resolve(r.token, e.as_evaluation()).unwrap();
            }
            if matches!(report.status, Status::Finished(_)) {
                break;
            }
        }
        let outcome = search.outcome();
        assert_eq!(outcome.stop_reason(), Some(StopReason::Budget));
        assert_eq!(
            outcome.actions().iter().map(|a| a.new_visits).sum::<u32>(),
            300,
            "k {k}"
        );
        assert_eq!(
            outcome.actions().iter().map(|a| a.visits).sum::<u32>(),
            300,
            "k {k}"
        );
        assert_eq!(search.in_flight(), 0);
    }
}

#[test]
fn halving_packets_respect_the_budget_and_barriers() {
    for k in [1, 3, 8, 50] {
        let mut search = Search::new(
            Othello::new(),
            Config {
                seed: 9,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(64)).unwrap();
        run(&mut search, k, &mut Hashed);
        assert_eq!(
            search
                .outcome()
                .actions()
                .iter()
                .map(|a| a.visits)
                .sum::<u32>(),
            64,
            "k {k} {:?}",
            search.outcome().stop_reason()
        );
    }
}

#[test]
fn search_finds_an_immediate_win_and_values_it() {
    // X holds 0 and 1 and wins at 2; O holds 3 and 4.
    let mut t = TicTacToe::default();
    for cell in [0, 3, 1, 4] {
        t.play(cell);
    }
    let mut search = Search::new(t, Config::default());
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(200)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().played_action(), Some(2));
    // The winning action is a terminal with the exact value; the visit-weighted root value also counts the eliminated losing moves.
    let win = search
        .outcome()
        .actions()
        .into_iter()
        .find(|a| a.action == 2)
        .unwrap();
    assert_eq!(win.value, Some(ZeroSum(1.0)));
}

#[test]
fn the_standardized_transform_finds_an_immediate_win() {
    // X holds 0 and 4 and wins at 8, the last legal cell, so neither ties nor the order of the edges choose it; O holds 1 and 2.
    let mut t = TicTacToe::default();
    for cell in [0, 1, 4, 2] {
        t.play(cell);
    }
    let config = Config {
        transform: Transform::Standardized,
        ..Config::default()
    };
    let mut search = Search::new(t, config);
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(200)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().played_action(), Some(8));
}

#[test]
fn the_standardized_transform_repeats_itself_and_measures_noise() {
    let visits = || {
        let config = Config {
            seed: 5,
            transform: Transform::Standardized,
            ..Config::default()
        };
        let mut search = Search::new(Othello::new(), config);
        search.begin(Spec::halving(300)).unwrap();
        run(&mut search, 1, &mut Hashed);
        assert!(search.noise.has_variation());
        let o = search.outcome();
        (
            o.played_action(),
            o.actions().iter().map(|a| a.visits).collect::<Vec<_>>(),
        )
    };
    assert_eq!(visits(), visits());
}

#[test]
fn tracking_converges_toward_the_minimax_value_of_tictactoe() {
    let mut search = Search::new(TicTacToe::default(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(20_000)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    // The game is a draw under perfect play.
    assert!(
        search.outcome().value().0.abs() < 0.25,
        "value {}",
        search.outcome().value().0
    );
    assert_eq!(TicTacToe::default().minimax(), 0);
}

#[test]
fn same_seed_gives_the_same_search() {
    let run_once = |seed| {
        let mut search = Search::new(
            Othello::new(),
            Config {
                seed,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(48)).unwrap();
        run(&mut search, 4, &mut Hashed);
        (root_visits(&search), search.outcome().played_action())
    };
    assert_eq!(run_once(5), run_once(5));
}

#[test]
fn degenerate_roots_finish_with_a_reason() {
    let mut search = Search::new(
        TicTacToe {
            cells: [1, 2, 1, 1, 2, 2, 2, 1, 1],
            to_move: 1,
        },
        Config::default(),
    );
    search.begin(Spec::halving(10)).unwrap();
    assert_eq!(
        search.step(1, &mut Vec::new()).status,
        Status::Finished(StopReason::TerminalRoot)
    );

    // One empty cell: a single legal action, after the root evaluation.
    let mut one = TicTacToe {
        cells: [1, 2, 1, 1, 2, 2, 2, 1, 0],
        to_move: 0,
    };
    one.to_move = 0;
    let mut search = Search::new(one, Config::default());
    search.begin(Spec::halving(10)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(
        search.outcome().stop_reason(),
        Some(StopReason::SingleAction)
    );
    assert_eq!(search.outcome().played_action(), Some(8));

    assert_eq!(
        Search::new(TicTacToe::default(), Config::default()).begin(Spec {
            budget: None,
            ..Spec::halving(1)
        }),
        Err(Error::HalvingWithoutBudget)
    );
}

#[test]
fn protocol_errors_leave_the_search_unchanged() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let actions = crate::_testing::legal(&requests[0].state);
    assert_eq!(
        search.resolve(
            token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions[..1],
                priors: &[1.0]
            }
        ),
        Err(Error::PriorCount)
    );
    let priors = [0.25; 4];
    assert_eq!(
        search.resolve(
            token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions,
                priors: &priors
            }
        ),
        Ok(())
    );
    assert_eq!(
        search.resolve(
            token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions,
                priors: &priors
            }
        ),
        Err(Error::UnknownToken)
    );
    let stale = Token {
        generation: 7,
        ..token
    };
    assert_eq!(
        search.resolve(
            stale,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions,
                priors: &priors
            }
        ),
        Err(Error::StaleToken)
    );
}

#[test]
fn excluded_root_actions_receive_no_visits() {
    let mut search = Search::new(Othello::new(), Config::default());
    search
        .begin(Spec {
            exclude: vec![19, 26],
            ..Spec::halving(40)
        })
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    for a in search.outcome().actions() {
        if a.action == 19 || a.action == 26 {
            assert_eq!(a.visits, 0);
            assert_eq!(a.improved, 0.0);
        }
    }
    assert_ne!(search.outcome().played_action(), Some(19));
}

/// A check that Hashed is usable with tic-tac-toe, whose state also hashes.
#[allow(dead_code)]
fn _hashable<T: Hash>() {}

#[allow(dead_code)]
fn _evaluated_is_constructible() -> Evaluated<u8, ZeroSum> {
    Evaluated {
        value: ZeroSum(0.0),
        actions: vec![],
        priors: vec![],
    }
}

#[test]
fn value_training_can_visit_a_forced_root_without_changing_the_move() {
    for masked in [false, true] {
        let game = TicTacToe {
            cells: [1, 1, 0, 2, 2, 1, 1, 2, if masked { 0 } else { 2 }],
            to_move: 0,
        };
        let config = Config {
            search_single_action: true,
            ..Default::default()
        };
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 4 }] {
            for budget in [0, 1, 13] {
                let mut search = Search::new(game, config);
                let mut spec = Spec {
                    root,
                    ..Spec::halving(budget)
                };
                if masked {
                    spec.exclude.push(8);
                }
                search.begin(spec).unwrap();
                run(&mut search, 5, &mut Uniform);
                let outcome = search.outcome();
                assert_eq!(outcome.played_action(), Some(2));
                assert_eq!(outcome.visits(), (u64::from(budget), u64::from(budget)));
                assert_eq!(outcome.stop_reason(), Some(StopReason::Budget));
                assert_eq!(
                    outcome.policy_value(),
                    Some(ZeroSum(if budget > 0 { 1.0 } else { 0.0 }))
                );
            }
        }
    }
    // An unbounded call cannot spend a finite visit allowance to refine a target.
    let mut search = Search::new(
        TicTacToe::default(),
        Config {
            search_single_action: true,
            ..Default::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            budget: None,
            exclude: (1..9).collect(),
            ..Spec::halving(0)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(
        search.outcome().stop_reason(),
        Some(StopReason::SingleAction)
    );
}
