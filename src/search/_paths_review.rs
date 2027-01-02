//! Regression tests for the review of path rules: illegal edges at the root and below it, saturated candidates of halving, roots that recur inside a path, and root masks before evaluation and after a move.

use super::_tests::run;
use super::*;
use crate::_testing::Uniform;
use crate::_testing::shuttle::{LEFT, RIGHT, Repetition, STAY, Shuttle};
use crate::game::{Player, Step, ZeroSum};
use std::cell::Cell;

/// Counts the copies played to check the history of one root.
#[derive(Clone)]
struct Counted<'a>(&'a Cell<u32>);

impl Game for Counted<'_> {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend(0..4);
    }

    fn play(&mut self, _: u8) {
        self.0.set(self.0.get() + 1);
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

#[test]
fn advancing_to_an_unexpanded_position_checks_each_new_move_once() {
    let checks = Cell::new(0);
    let mut search = Search::new(Counted(&checks), Config::default());
    checks.set(0);
    search.advance(2).unwrap();
    search.begin(Spec::halving(0)).unwrap();
    run(&mut search, 1, &mut Uniform);
    // One move to reach the new root, then four checks on its history.
    assert_eq!(checks.get(), 5);
}

#[test]
fn starting_and_evaluating_an_unrestricted_root_checks_each_move_once() {
    let checks = Cell::new(0);
    let mut search = Search::new(Counted(&checks), Config::default());
    search.begin(Spec::halving(0)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let result = Evaluation {
        value: ZeroSum(0.5),
        actions: &[2, 1, 0, 3],
        priors: &[0.0, 0.0, 0.0, 1.0],
    };
    search.resolve(requests[0].token, result).unwrap();
    assert_eq!(search.outcome().played_action(), Some(3));
    assert_eq!(checks.get(), 4);
    for exclude in [vec![3], vec![3], vec![]] {
        let masked = !exclude.is_empty();
        search
            .begin(Spec {
                exclude,
                ..Spec::halving(0)
            })
            .unwrap();
        search.step(1, &mut requests);
        assert_eq!(search.outcome().played_action() == Some(3), !masked);
    }
}

#[test]
fn variations_only_replay_lines_as_requested() {
    let checks = Cell::new(0);
    let mut search = Search::new(Counted(&checks), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            exclude: vec![1],
            ..Spec::halving(128)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    checks.set(0);
    let out = search.outcome();
    assert_eq!(
        out.variations(1).collect::<Vec<_>>(),
        [(0, vec![0]), (2, vec![2]), (3, vec![3])]
    );
    assert_eq!(checks.get(), 0);
    let mut lines = out.variations(2);
    assert_eq!(checks.get(), 0);
    let (action, line) = lines.next().unwrap();
    assert_eq!(action, 0);
    assert_eq!(line.len(), 2);
    assert_eq!(checks.get(), 2);
    assert_eq!(line, out.variation(action, 2).unwrap());
}

/// Shuttle without its key, so that the search builds a tree; the path check still applies.
#[derive(Clone, Debug)]
struct Keyless(Shuttle);

impl Game for Keyless {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> Player {
        self.0.to_move()
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        self.0.legal_actions(out);
    }
    fn play(&mut self, a: u8) {
        self.0.play(a);
    }
    fn try_play(&mut self, a: u8) -> Step<ZeroSum> {
        self.0.try_play(a)
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
}

/// Shuttle whose legal actions leave out those illegal on the path, so that no path check ever refuses one: the game that a search with path checks must behave like.
#[derive(Clone, Debug)]
struct Pruned(Shuttle);

impl Game for Pruned {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> Player {
        self.0.to_move()
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        let mut all = Vec::new();
        self.0.legal_actions(&mut all);
        out.extend(
            all.into_iter()
                .filter(|&a| self.0.clone().try_play(a) != Step::Illegal),
        );
    }
    fn play(&mut self, a: u8) {
        self.0.play(a);
    }
    fn try_play(&mut self, a: u8) -> Step<ZeroSum> {
        self.0.try_play(a)
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
}

/// Visits and values per action of a finished search.
fn root_stats<G: Game<Action = u8, Utility = ZeroSum>>(
    search: &Search<G>,
) -> Vec<(u8, u32, Option<f64>)> {
    let mut out: Vec<(u8, u32, Option<f64>)> = search
        .outcome()
        .actions()
        .iter()
        .filter(|a| a.visits > 0)
        .map(|a| (a.action, a.visits, a.value.map(|v| v.0)))
        .collect();
    out.sort_by_key(|&(a, _, _)| a);
    out
}

#[test]
fn edges_illegal_on_the_path_act_as_if_they_were_never_legal() {
    let mut start = Shuttle::new(Repetition::Illegal);
    start.play(RIGHT);
    let spec = Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        ..Spec::halving(400)
    };
    let mut checked = Search::new(Keyless(start.clone()), Config::default());
    checked.begin(spec.clone()).unwrap();
    run(&mut checked, 1, &mut Uniform);
    let mut pruned = Search::new(Pruned(start), Config::default());
    pruned.begin(spec).unwrap();
    run(&mut pruned, 1, &mut Uniform);
    let (a, b) = (root_stats(&checked), root_stats(&pruned));
    assert_eq!(a.len(), b.len(), "{a:?} against {b:?}");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((x.0, x.1), (y.0, y.1), "{a:?} against {b:?}");
        assert!(
            (x.2.unwrap() - y.2.unwrap()).abs() < 1e-9,
            "{a:?} against {b:?}"
        );
    }
}

#[test]
fn a_forbidden_return_move_cannot_starve_its_zero_prior_siblings() {
    check_forbidden_return(Config::default(), 2);
    for interior in [Interior::Tracking, Interior::Uct { c: 1.0 }] {
        let config = Config {
            progressive_widening: true,
            interior,
            ..Config::default()
        };
        check_forbidden_return(config, 1);
        check_forbidden_return(config, 2);
    }
}

fn check_forbidden_return(config: Config, k: u32) {
    let mut s = Search::new(Shuttle::new(Repetition::Illegal), config);
    s.begin(Spec::halving(3)).unwrap();
    let mut requests = Vec::new();
    // The root goes right. The next evaluation assigns all mass to going back left, forbidden on this history.
    for priors in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]] {
        s.step(1, &mut requests);
        s.resolve(
            requests.pop().unwrap().token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &[LEFT, STAY, RIGHT],
                priors: &priors,
            },
        )
        .unwrap();
    }
    assert_eq!(s.step(k, &mut requests).placed, k);
    let positions: Vec<_> = requests.iter().map(|r| r.state.at).collect();
    assert_eq!(positions, &[1, 2][..k as usize]);
    if k == 1 {
        // Leave the first request pending. A second packet must still have room for the other legal move.
        assert_eq!(s.step(1, &mut requests).placed, 1);
        assert_eq!(requests[1].state.at, 2);
    }
    s.cancel();
}

/// A corridor: at the root, action 0 leads to a state whose only action is illegal on every path, and action 1 to a state whose only action ends the game drawn.
#[derive(Clone, Debug, PartialEq)]
struct Corridor(u8);

impl Game for Corridor {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> Player {
        self.0 % 2
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.0 {
            0 => out.extend([0, 1]),
            1 | 2 => out.push(0),
            _ => {}
        }
    }
    fn play(&mut self, a: u8) {
        self.0 = match self.0 {
            0 => 1 + a,
            _ => 3,
        };
    }
    fn try_play(&mut self, a: u8) -> Step<ZeroSum> {
        if self.0 == 1 {
            return Step::Illegal;
        }
        self.play(a);
        Step::Legal
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 3).then_some(ZeroSum(0.0))
    }
}

#[test]
fn a_candidate_that_can_take_no_more_visits_does_not_stop_halving() {
    for root in [RootPolicy::Halving { candidates: 2 }, RootPolicy::Interior] {
        let mut search = Search::new(Corridor(0), Config::default());
        search
            .begin(Spec {
                root,
                noise: Noise::Zero,
                ..Spec::halving(32)
            })
            .unwrap();
        run(&mut search, 1, &mut Uniform);
        assert_eq!(
            search.outcome().stop_reason(),
            Some(StopReason::Budget),
            "{root:?}"
        );
        let to_draw = search
            .outcome()
            .actions()
            .into_iter()
            .find(|a| a.action == 1)
            .unwrap();
        assert!(to_draw.new_visits >= 30, "{root:?}: {to_draw:?}");
    }
}

#[test]
fn the_principal_variation_obeys_the_history_of_the_played_line() {
    for rule in [Repetition::Draw, Repetition::Illegal, Repetition::Threefold] {
        for seed in 0..20 {
            let state = Shuttle::new(rule);
            let mut search = Search::new(
                state.clone(),
                Config {
                    seed,
                    transform: Transform::Gumbel,
                    ..Config::default()
                },
            );
            search.begin(Spec::halving(256)).unwrap();
            run(&mut search, 4, &mut Uniform);
            let line = search.outcome().principal_variation();
            assert_eq!(line.first().copied(), search.outcome().played_action());
            let out = search.outcome();
            for (first, _, _) in out.visit_counts() {
                let mut board = state.clone();
                let Some(other) = out.variation(first, usize::MAX) else {
                    assert_eq!(board.try_play(first), Step::Illegal);
                    continue;
                };
                if Some(first) == out.played_action() {
                    assert_eq!(other, line);
                }
                assert_eq!(other.first(), Some(&first));
                for (ply, &action) in other.iter().enumerate() {
                    assert!(board.outcome().is_none());
                    match board.try_play(action) {
                        Step::Legal => {}
                        Step::Illegal => {
                            panic!("illegal move at {ply} in {other:?} under {rule:?}")
                        }
                        Step::Terminal(_) => assert_eq!(ply + 1, other.len(), "{rule:?} {other:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn an_unevaluated_root_never_plays_an_action_illegal_on_its_history() {
    let mut start = Shuttle::new(Repetition::Illegal);
    start.play(RIGHT);
    let mut search = Search::new(start, Config::default());
    search.begin(Spec::halving(64)).unwrap();
    search.step(1, &mut Vec::new());
    search.cancel();
    let played = search.outcome().played_action();
    assert!(played.is_some_and(|a| a != LEFT), "{played:?}");
    assert_eq!(search.outcome().variation(LEFT, 1), None);
}

#[test]
fn a_move_drops_the_exclusions_of_the_old_root() {
    let mut search = Search::new(Shuttle::new(Repetition::Draw), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            exclude: vec![STAY],
            ..Spec::halving(300)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    search.advance(RIGHT).unwrap();
    let len = search.store.node(search.root).unwrap().len;
    let stay = (0..len)
        .find(|&e| search.store.action(search.root, e) == Some(STAY))
        .unwrap();
    assert!(!search.excluded(stay));
}

/// Both first moves reach the same node. Its only action leads to a new state on one history and ends the game on the other.
#[derive(Clone)]
struct Fork {
    depth: u8,
    first: u8,
}

impl Game for Fork {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.depth % 2
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.depth {
            0 => out.extend([0, 1]),
            1 | 2 => out.push(0),
            _ => {}
        }
    }

    fn play(&mut self, a: u8) {
        if self.depth == 0 {
            self.first = a;
        }
        self.depth += 1;
    }

    fn try_play(&mut self, a: u8) -> Step<ZeroSum> {
        if self.depth == 1 && self.first == 1 {
            return Step::Terminal(ZeroSum(1.0));
        }
        self.play(a);
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.depth == 3).then_some(ZeroSum(0.0))
    }

    fn key(&self) -> Option<u128> {
        Some(u128::from(self.depth))
    }
}

#[test]
fn a_pending_child_on_one_history_does_not_block_a_terminal_on_another() {
    for spill in [Spill::Root, Spill::Lateral] {
        let mut search = Search::new(
            Fork { depth: 0, first: 0 },
            Config {
                spill,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(16)
            })
            .unwrap();
        let mut requests = Vec::new();
        for (depth, actions) in [(0, &[0, 1][..]), (1, &[0][..])] {
            search.step(2, &mut requests);
            assert_eq!(requests.len(), 1);
            let r = requests.pop().unwrap();
            assert_eq!(r.state.depth, depth);
            search
                .resolve(
                    r.token,
                    Evaluation {
                        value: ZeroSum(0.0),
                        actions,
                        priors: &vec![1.0; actions.len()],
                    },
                )
                .unwrap();
        }
        // Catch up the second incoming edge, then send a visit down each line in one packet.
        assert_eq!(search.step(1, &mut requests).placed, 1);
        assert!(requests.is_empty(), "{spill:?}");
        assert_eq!(search.step(2, &mut requests).placed, 2);
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].state.first, 0);
        assert_eq!(search.in_flight(), 1);
        let shared = search.child_of(search.root, 0);
        assert_eq!(shared, search.child_of(search.root, 1));
        let r = search.store.path_results(shared, 0).unwrap();
        assert_eq!((r.count, r.mean()), (1, ZeroSum(1.0)));
        search.cancel();
        assert_eq!(search.outcome().actions()[1].new_visits, 2);
        run(&mut search, 2, &mut Uniform);
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    }
}
