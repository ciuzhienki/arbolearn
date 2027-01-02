//! Tests of path rules: path checks that make moves illegal or end the game on one path, on a game whose keys admit cycles.

use super::_graph::assert_drained_graph;
use super::_tests::run;
use super::*;
use crate::_testing::Uniform;
use crate::_testing::shuttle::{LEFT, RIGHT, Repetition, STAY, Shuttle, action_values, solve};
use crate::game::{Step, ZeroSum};

mod terminal;

/// Whether `action` is optimal at the start under `rule`.
fn optimal(rule: Repetition, action: u8) -> bool {
    let values = action_values(&Shuttle::new(rule));
    let best = values
        .iter()
        .filter_map(|&(_, v)| v)
        .fold(f64::NEG_INFINITY, f64::max);
    values.iter().any(|&(a, v)| a == action && v == Some(best))
}

#[test]
fn searches_converge_to_the_exact_value_under_both_rules() {
    for rule in [Repetition::Draw, Repetition::Illegal] {
        let exact = solve(&Shuttle::new(rule));
        for k in [1, 8] {
            for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 16 }] {
                let mut search = Search::new(Shuttle::new(rule), Config::default());
                search
                    .begin(Spec {
                        root,
                        ..Spec::halving(3000)
                    })
                    .unwrap();
                run(&mut search, k, &mut Uniform);
                let played = search.outcome().played_action().unwrap();
                assert!(
                    optimal(rule, played),
                    "{rule:?} k {k} {root:?}: played {played}"
                );
                let value = search
                    .outcome()
                    .actions()
                    .iter()
                    .find(|a| a.action == played)
                    .unwrap()
                    .value
                    .unwrap()
                    .0;
                assert!(
                    (value - exact).abs() < 0.25,
                    "{rule:?} k {k} {root:?}: value {value}, exact {exact}"
                );
                assert_drained_graph(&search);
            }
        }
    }
}

#[test]
fn repetitions_are_kept_per_edge_and_never_become_nodes() {
    let mut search = Search::new(Shuttle::new(Repetition::Draw), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(2000)
        })
        .unwrap();
    run(&mut search, 4, &mut Uniform);
    let store = &search.store;
    assert!(!store.path.is_empty());
    for (&(n, edge), results) in &store.path {
        let count = results.count;
        assert!(count > 0);
        assert_eq!(results.mean().0, 0.0, "draws only");
        // A path terminal may share its edge with a child reached on other paths, but it never creates one.
        let i = store.stat(n, edge).unwrap();
        assert!(store.stats.visits[i] >= count);
    }
    assert_drained_graph(&search);
    // Statistics resets clear the side table with the rest.
    search.begin(Spec::halving(8)).unwrap();
    assert!(search.store.path.is_empty());
}

/// Both first moves lead to the same decision. On the second history, a path terminal overrides the usual win on move zero.
#[derive(Clone, Default)]
struct SharedDecision {
    first: Option<u8>,
    result: Option<f64>,
}

impl Game for SharedDecision {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.result.is_none() {
            out.extend([0, 1]);
        }
    }

    fn play(&mut self, action: u8) {
        if self.first.is_some() {
            self.result = Some(if action == 0 { 1. } else { 0.25 });
        } else {
            self.first = Some(action);
        }
    }

    fn try_play(&mut self, action: u8) -> Step<Self::Utility> {
        if self.first == Some(1) && action == 0 {
            return Step::Terminal(ZeroSum(-1.));
        }
        self.play(action);
        Step::Legal
    }

    fn outcome(&self) -> Option<Self::Utility> {
        self.result.map(ZeroSum)
    }

    fn key(&self) -> Option<u128> {
        (self.first.is_some() && self.result.is_none()).then_some(1)
    }
}

#[test]
fn an_awaiting_root_validates_moves_before_its_first_evaluation() {
    let mut search = Search::new(SharedDecision::default(), Config::default());
    assert_eq!(search.advance(2), Err(Error::UnknownAction));
    assert_eq!(search.root_state().first, None);
    search.advance(0).unwrap();
    assert_eq!(search.root_state().first, Some(0));
    search.begin(Spec::halving(8)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().played_action(), Some(0));
}

#[test]
fn a_cancelled_child_can_be_advanced_or_evaluated_as_the_new_root() {
    let mut search = Search::new(SharedDecision::default(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    let evaluation = |actions: &'static [u8]| Evaluation {
        value: ZeroSum(0.0),
        actions,
        priors: &[1.0, 1.0],
    };
    search.step(1, &mut requests);
    search
        .resolve(requests.pop().unwrap().token, evaluation(&[0, 1]))
        .unwrap();
    search.step(1, &mut requests);
    let action = requests.pop().unwrap().state.first.unwrap();
    search.cancel();
    search.advance(action).unwrap();

    // A cancelled leaf has no stored action list. Both paths must consult the game.
    let mut next = search.clone();
    assert_eq!(next.advance(3), Err(Error::UnknownAction));
    assert_eq!(next.root_state().first, Some(action));
    next.advance(1).unwrap();
    assert_eq!(next.root_state().outcome(), Some(ZeroSum(0.25)));

    search.begin(Spec::halving(8)).unwrap();
    search.step(1, &mut requests);
    let token = requests.pop().unwrap().token;
    assert_eq!(
        search.resolve(token, evaluation(&[2, 1])),
        Err(Error::InvalidActions)
    );
    assert!(!search.drained());
    search.resolve(token, evaluation(&[1, 0])).unwrap();
    assert!(search.drained());
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(search.outcome().visits().1, 8);
}

#[test]
fn index_rules_use_the_mixed_value_when_histories_disagree_on_a_terminal() {
    for interior in [
        Interior::Uct { c: 0. },
        Interior::Puct {
            c: 0.,
            fpu: 0.,
            loss: None,
        },
    ] {
        let mut search = Search::new(
            SharedDecision::default(),
            Config {
                interior,
                variance: true,
                ..Config::default()
            },
        );
        // Cache the win via move zero, then reach the shared node via move one.
        search
            .begin(Spec {
                noise: Noise::Zero,
                root: RootPolicy::Halving { candidates: 1 },
                ..Spec::halving(2)
            })
            .unwrap();
        run(&mut search, 1, &mut Uniform);
        search.advance(1).unwrap();
        search
            .begin(Spec {
                statistics: Statistics::Keep,
                ..Spec::halving(2)
            })
            .unwrap();
        run(&mut search, 2, &mut Uniform);
        let mixed = &search.outcome().actions()[0];
        assert_eq!(mixed.value, Some(ZeroSum(0.)));
        // The edge mixes history-specific payoffs with a linked child.
        // Changing its continuation would also need the missing histories.
        assert_eq!(
            search.outcome().revalue(crate::root::Rule::GREEDY),
            Err(crate::root::Error::NoDecision)
        );
        assert_eq!(
            search
                .outcome()
                .revalue_many([crate::root::TreeRule::default()]),
            Err(crate::root::Error::NoDecision)
        );
        // The two equally weighted histories return +1 and -1 without any chance events.
        let spread = mixed.spread.unwrap();
        assert_eq!(
            (spread.noise, spread.luck, spread.error),
            (1., 0., Some(1.))
        );
        // Both the single-visit scan and the packet allocator should prefer 0.25 over the average of +1 and -1.
        for k in [1, 2] {
            let mut s = search.clone();
            s.begin(Spec {
                statistics: Statistics::Keep,
                root: RootPolicy::Interior,
                ..Spec::halving(k)
            })
            .unwrap();
            run(&mut s, k, &mut Uniform);
            assert_eq!(
                s.outcome().action_visits(1),
                Some((1 + u64::from(k), u64::from(k)))
            );
        }
    }
}

#[test]
fn moves_illegal_on_the_root_history_are_excluded_and_refused() {
    let mut search = Search::new(Shuttle::new(Repetition::Illegal), Config::default());
    search.begin(Spec::halving(64)).unwrap();
    run(&mut search, 4, &mut Uniform);
    search.advance(RIGHT).unwrap();
    // Back to the start square is illegal on this history, though the key of the root allows it.
    search.begin(Spec::halving(64)).unwrap();
    run(&mut search, 4, &mut Uniform);
    let left = search
        .outcome()
        .actions()
        .into_iter()
        .find(|a| a.action == LEFT)
        .unwrap();
    assert_eq!(left.new_visits, 0);
    assert_ne!(search.outcome().played_action(), Some(LEFT));
    assert_eq!(search.advance(LEFT), Err(Error::IllegalAction));
    assert_eq!(search.root_state().at, 1);
    assert_eq!(search.advance(STAY), Ok(()));
}

#[test]
fn a_move_that_ends_the_game_on_its_path_leaves_a_terminal_root() {
    let mut search = Search::new(Shuttle::new(Repetition::Draw), Config::default());
    search.advance(RIGHT).unwrap();
    // Left recreates the starting state, a draw on this path.
    search.advance(LEFT).unwrap();
    search.begin(Spec::halving(8)).unwrap();
    let report = search.step(4, &mut Vec::new());
    assert_eq!(report.status, Status::Finished(StopReason::TerminalRoot));
    assert_eq!(search.outcome().value().0, 0.0);
}

#[test]
fn dobutsu_shogi_search_stays_sound_across_cycles_and_repetitions() {
    use crate::_testing::dobutsu::{Dobutsu, EMPTY, LION, piece, step_action};

    for (name, root, budget) in [
        ("opening", Dobutsu::new(), 512),
        (
            "lions",
            {
                let mut board = [EMPTY; 12];
                board[9] = piece(0, LION);
                board[2] = piece(1, LION);
                Dobutsu::from_parts(board, [[0; 3]; 2], 0)
            },
            1024,
        ),
    ] {
        for k in [1, 4] {
            let mut search = Search::new(root.clone(), Config::default());
            search.begin(Spec::halving(budget)).unwrap();
            run(&mut search, k, &mut Uniform);
            assert!(search.outcome().played_action().is_some(), "{name} k {k}");
            assert_drained_graph(&search);
        }
    }
    // Advancing through two full cycles turns the third return into a drawn terminal root.
    let mut board = [EMPTY; 12];
    board[9] = piece(0, LION);
    board[2] = piece(1, LION);
    let mut search = Search::new(
        Dobutsu::from_parts(board, [[0; 3]; 2], 0),
        Config::default(),
    );
    let cycle = [
        step_action(9, 10),
        step_action(2, 1),
        step_action(10, 9),
        step_action(1, 2),
    ];
    for _ in 0..2 {
        for &mv in &cycle {
            search.advance(mv).unwrap();
        }
    }
    search.begin(Spec::halving(8)).unwrap();
    let report = search.step(4, &mut Vec::new());
    assert_eq!(report.status, Status::Finished(StopReason::TerminalRoot));
    assert_eq!(search.outcome().value().0, 0.0);
}

/// Checking the root support should not have to execute a transition.
#[derive(Clone)]
struct ReadOnly<'a> {
    plays: &'a std::cell::Cell<usize>,
    chance: bool,
}

impl Game for ReadOnly<'_> {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend([0, 1, 2]);
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.chance {
            out.extend([(0, 2.), (1, 1.), (2, 1.)]);
        }
        self.chance
    }

    fn check_play(&self, action: u8) -> Step<ZeroSum> {
        match action {
            0 => Step::Illegal,
            1 => Step::Terminal(ZeroSum(0.5)),
            _ => Step::Legal,
        }
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        let step = self.check_play(action);
        if step == Step::Legal {
            self.play(action);
        }
        step
    }

    fn play(&mut self, _: u8) {
        self.plays.set(self.plays.get() + 1);
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

#[test]
fn root_checks_distinguish_path_answers_without_playing() {
    use crate::game::HistoryTree;
    for chance in [false, true] {
        let plays = std::cell::Cell::new(0);
        let root = ReadOnly {
            plays: &plays,
            chance,
        };
        let mut search = Search::new(root.clone(), Config::default());
        assert_eq!(search.root_support_len(), 2);
        search
            .begin(Spec {
                exclude: vec![2],
                ..Spec::halving(2)
            })
            .unwrap();
        assert_eq!(search.root_support_len(), 1);
        assert_eq!(plays.get(), 0);
        let history = HistoryTree::new(root, (ZeroSum(-1.), ZeroSum(1.)));
        let mut moves = vec![9];
        history.legal_actions(&mut moves);
        assert_eq!(moves, [9, 1, 2]);
        let mut outcomes = vec![];
        assert_eq!(history.chance_outcomes(&mut outcomes), chance);
        if chance {
            assert_eq!(outcomes, [(1, 1.), (2, 1.)]);
        }
        let search = Search::new(history.clone(), Config::default());
        assert_eq!(search.root_support_len(), 2);
        assert_eq!(plays.get(), 0);
        assert_eq!(history.check_play(1), Step::Legal);
        let mut terminal = history;
        assert_eq!(terminal.try_play(1), Step::Legal);
        assert_eq!(terminal.outcome(), Some(ZeroSum(0.5)));
    }
}
