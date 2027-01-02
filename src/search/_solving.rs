//! Tests of bounds: soundness against exact solvers, proofs and their lengths, pruning, absorption, and stopping.

mod _history;
mod _targets;

use std::collections::{HashMap, HashSet};

use super::_store::{Kind, NONE};
use super::_tests::run;
use super::*;
use crate::_testing::endgame::{Heuristic, Rollouts, positions, solve};
use crate::_testing::othello::Othello;
use crate::_testing::shuttle::{Repetition, Shuttle};
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Bounded, Inner, Tree, Uniform};
use crate::driver::Evaluator;
use crate::game::{Player, Step, ZeroSum};
use crate::rng::Rng;

fn spec(budget: Option<u32>, root: RootPolicy) -> Spec<u8> {
    Spec {
        budget,
        root,
        noise: Noise::Zero,
        exclude: vec![],
        statistics: Statistics::Reset,
    }
}

/// Checks that the bounds of every node reachable from the root contain the exact value of its state for player 0.
fn assert_sound<G: Game<Utility = ZeroSum>>(search: &Search<G>, exact: &mut impl FnMut(&G) -> f64) {
    let mut seen = HashSet::new();
    let mut stack = vec![(search.root, search.root_state.clone())];
    while let Some((n, state)) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let Some((lo, hi)) = search.store.interval(n, 0) {
            let v = exact(&state);
            assert!(lo <= v && v <= hi, "node {n}: {v} outside [{lo}, {hi}]");
            if search.store.exact(n) {
                assert_eq!(
                    search.store.value(n).0,
                    v,
                    "node {n} is exact at the wrong value"
                );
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

/// The exact value of an Othello position for player 0, memoized.
fn othello_value(memo: &mut HashMap<Othello, f64>, p: &Othello) -> f64 {
    *memo.entry(*p).or_insert_with(|| {
        let v = f64::from(solve(p, -1, 1));
        if p.to_move == 0 { v } else { -v }
    })
}

/// Drives a search with packets of `k`, checking soundness every few steps, until it finishes.
fn drive_checked<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    search: &mut Search<G>,
    evaluator: &mut E,
    k: u32,
    exact: &mut impl FnMut(&G) -> f64,
) {
    let mut requests = Vec::new();
    let mut out = Vec::new();
    for round in 0..200_000_u32 {
        requests.clear();
        let report = search.step(k, &mut requests);
        let batch: Vec<&G> = requests.iter().map(|r| &r.state).collect();
        out.clear();
        evaluator.evaluate(&batch, &mut out);
        for (r, e) in requests.iter().zip(&out) {
            search.resolve(r.token, e.as_evaluation()).unwrap();
        }
        // Checkpoints at powers of two keep the walks of the graph linear in the length of the search.
        if round.is_power_of_two() {
            assert_sound(search, exact);
        }
        if matches!(report.status, Status::Finished(_)) {
            assert_sound(search, exact);
            return;
        }
    }
    panic!("the search did not finish");
}

#[test]
fn open_decisions_share_the_range_until_a_terminal_is_found() {
    let mut search = Search::new(Bounded(TicTacToe::default()), Config::default());
    search.begin(Spec::halving(64)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert!(search.store.nodes.len() > 32);
    assert_eq!(search.store.bounds.len(), 1);
    let action = search.outcome().played_action().unwrap();
    search.advance(action).unwrap();
    assert_eq!(search.store.bounds.len(), 1);
    for n in 0..search.store.nodes.len() as u32 {
        assert_eq!(search.store.interval(n, 1), Some((-1.0, 1.0)));
    }
    assert_eq!(search.store.interval(NONE, 0), None);

    search.begin(Spec::halving(1024)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.store.bounds.len(), search.store.nodes.len());
    assert!(search.store.nodes.iter().any(|n| n.kind == Kind::Terminal));
    assert_sound(&search, &mut |state| f64::from(state.0.minimax()));
}

#[test]
fn bounds_contain_the_exact_values_during_othello_endgame_searches() {
    let mut memo = HashMap::new();
    for (index, e) in positions(4, 9, 11).iter().enumerate() {
        for k in [1, 4] {
            for root in [RootPolicy::Halving { candidates: 16 }, RootPolicy::Interior] {
                let rng = Rng::new(index as u64);
                let config = Config {
                    seed: index as u64,
                    ..Config::default()
                };
                let mut keyed = Search::new(Bounded(e.position), config);
                keyed.begin(spec(Some(600), root)).unwrap();
                let mut exact = |g: &Bounded<Othello>| othello_value(&mut memo, &g.0);
                drive_checked(
                    &mut keyed,
                    &mut Inner(Rollouts { rng, playouts: 2 }),
                    k,
                    &mut exact,
                );
                let mut tree = Search::new(Tree(Bounded(e.position)), config);
                tree.begin(spec(Some(600), root)).unwrap();
                let mut exact = |g: &Tree<Bounded<Othello>>| othello_value(&mut memo, &g.0.0);
                drive_checked(&mut tree, &mut Inner(Heuristic), k, &mut exact);
            }
        }
    }
}

#[test]
fn tic_tac_toe_is_solved_as_a_draw() {
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 9 }] {
        let budget = matches!(root, RootPolicy::Halving { .. }).then_some(200_000);
        let mut search = Search::new(Bounded(TicTacToe::default()), Config::default());
        search.begin(spec(budget, root)).unwrap();
        let mut memo = HashMap::new();
        let mut exact =
            |g: &Bounded<TicTacToe>| *memo.entry(g.0).or_insert_with(|| f64::from(g.0.minimax()));
        drive_checked(&mut search, &mut Uniform, 2, &mut exact);
        let outcome = search.outcome();
        assert_eq!(outcome.stop_reason(), Some(StopReason::Solved), "{root:?}");
        assert_eq!(outcome.bounds(), Some((0.0, 0.0)));
        assert_eq!(outcome.value(), ZeroSum(0.0));
    }
}

/// The positions of tic-tac-toe reachable from the empty board that are not over.
fn tic_tac_toe_positions() -> Vec<TicTacToe> {
    let mut seen = HashSet::new();
    let mut stack = vec![TicTacToe::default()];
    let mut out = Vec::new();
    let mut moves = Vec::new();
    while let Some(p) = stack.pop() {
        if !seen.insert(p) || p.is_over() {
            continue;
        }
        out.push(p);
        moves.clear();
        p.legal_moves(&mut moves);
        for &m in &moves {
            let mut next = p;
            next.play(m);
            stack.push(next);
        }
    }
    out
}

/// The value of a position for the player to move.
fn for_mover(p: &TicTacToe) -> i32 {
    if p.to_move == 0 {
        p.minimax()
    } else {
        -p.minimax()
    }
}

#[test]
fn a_solved_root_plays_by_proof_length() {
    let mut checked = (0, 0, 0);
    for p in tic_tac_toe_positions() {
        let value = for_mover(&p);
        if value == 0 {
            continue;
        }
        let mut search = Search::new(Bounded(p), Config::default());
        search.begin(spec(None, RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut Uniform);
        let outcome = search.outcome();
        if outcome.stop_reason() == Some(StopReason::SingleAction) {
            continue;
        }
        assert_eq!(outcome.stop_reason(), Some(StopReason::Solved), "{p:?}");
        let mover = p.to_move as Player;
        let sign = if mover == 0 { 1.0 } else { -1.0 };
        let (lo, hi) = outcome.bounds().unwrap();
        assert!(
            lo * sign <= f64::from(value) && f64::from(value) <= hi * sign
                || lo * sign >= f64::from(value) && f64::from(value) >= hi * sign
        );
        if outcome.proof().is_none() {
            // The search stops once one action is proven no worse than the others, which can precede an exact root: a forced move, or a loss.
            let mut next = p;
            next.play(outcome.played_action().unwrap());
            assert_eq!(for_mover(&next), -value);
            checked.2 += 1;
            continue;
        }
        assert_eq!(outcome.value().of(mover), f64::from(value));
        let played = outcome.played_action().unwrap();
        let actions = outcome.actions();
        let chosen = actions.iter().find(|a| a.action == played).unwrap();
        let mut next = p;
        next.play(played);
        assert_eq!(
            for_mover(&next),
            -value,
            "{p:?} played a move of the wrong value"
        );
        // The root proof goes through the played action.
        assert_eq!(outcome.proof(), chosen.proof.map(|l| l + 1));
        let lengths: Vec<u32> = actions
            .iter()
            .filter(|a| {
                a.bounds
                    .is_some_and(|(lo, hi)| lo == hi && lo * sign == f64::from(value))
            })
            .filter_map(|a| a.proof)
            .collect();
        // A win plays the shortest proof among the winning actions proven so far.
        assert!(value > 0);
        assert_eq!(chosen.proof, lengths.iter().copied().min());
        checked.0 += 1;
        checked.1 += assert_proof_lengths(&search);
    }
    assert!(checked.0 > 100 && checked.1 > 100, "{checked:?}");
}

/// Checks the proof of every exact decision node and returns the number of certain losses among them: a loss is proven once every child is, through the longest proof; any other value through the child its proof names.
fn assert_proof_lengths<G: Game<Utility = ZeroSum>>(search: &Search<G>) -> u32 {
    let mut losses = 0;
    for n in 0..search.store.nodes.len() as u32 {
        let node = &search.store.nodes[n as usize];
        if node.kind != Kind::Decision || !search.store.exact(n) {
            continue;
        }
        let p = node.player;
        let v = search.store.value(n).of(p);
        let children: Vec<(u32, u32)> = search
            .store
            .touched(n)
            .map(|i| (search.store.stats.edge[i], search.store.stats.child[i]))
            .collect();
        let length = |c: u32| search.store.bounds[c as usize].proof;
        let bound = search.store.bounds[n as usize];
        if v == -1.0 {
            assert_eq!(children.len() as u32, node.len);
            assert!(children.iter().all(|&(_, c)| search.store.exact(c)));
            let longest = children.iter().map(|&(_, c)| length(c)).max().unwrap();
            assert_eq!(bound.proof, longest + 1);
            losses += 1;
        } else {
            let &(_, c) = children
                .iter()
                .find(|&&(e, _)| e == bound.proof_edge)
                .unwrap();
            assert!(search.store.exact(c));
            assert_eq!(search.store.value(c).of(p), v);
            assert_eq!(bound.proof, length(c) + 1);
        }
    }
    losses
}

#[test]
fn an_exact_child_absorbs_visits_without_evaluations() {
    // The first player wins at once by completing the top row.
    let mut p = TicTacToe::default();
    for m in [0, 3, 1, 4] {
        p.play(m);
    }
    let mut search = Search::new(Bounded(p), Config::default());
    search.begin(spec(Some(50), RootPolicy::Interior)).unwrap();
    run(&mut search, 1, &mut Uniform);
    let outcome = search.outcome();
    assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
    assert_eq!(outcome.played_action(), Some(2));
    assert_eq!(outcome.proof(), Some(1));
}

/// Shuttle with its utility range declared.
#[derive(Clone, Debug)]
struct Ranged(Shuttle);

impl Game for Ranged {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> Player {
        self.0.to_move()
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        self.0.legal_actions(out);
    }
    fn play(&mut self, action: u8) {
        self.0.play(action);
    }
    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        self.0.try_play(action)
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
    fn key(&self) -> Option<u128> {
        self.0.key()
    }
    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-2.0), ZeroSum(3.0)))
    }
}

#[test]
fn a_path_answer_turns_bounds_off() {
    for rule in [Repetition::Draw, Repetition::Illegal] {
        let mut search = Search::new(Ranged(Shuttle::new(rule)), Config::default());
        assert!(search.outcome().bounds().is_some());
        search.begin(spec(Some(200), RootPolicy::Interior)).unwrap();
        run(&mut search, 1, &mut Uniform);
        assert_eq!(search.outcome().bounds(), None, "{rule:?}");
        assert_ne!(search.outcome().stop_reason(), Some(StopReason::Solved));
    }
}

#[test]
fn games_without_a_range_never_prove() {
    let mut search = Search::new(TicTacToe::default(), Config::default());
    search
        .begin(spec(Some(3000), RootPolicy::Interior))
        .unwrap();
    run(&mut search, 4, &mut Uniform);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(search.outcome().bounds(), None);
    assert!(
        search
            .outcome()
            .actions()
            .iter()
            .all(|a| a.bounds.is_none())
    );
}

#[test]
fn othello_endgames_are_solved_to_the_solver_value() {
    for (index, e) in positions(30, 10, 13).iter().enumerate() {
        for keyed in [true, false] {
            let config = Config {
                seed: index as u64,
                ..Config::default()
            };
            let (stop, bounds, played) = if keyed {
                let mut search = Search::new(Bounded(e.position), config);
                search.begin(spec(None, RootPolicy::Interior)).unwrap();
                run(&mut search, 4, &mut Inner(Heuristic));
                let o = search.outcome();
                (o.stop_reason(), o.bounds(), o.played_action())
            } else {
                let mut search = Search::new(Tree(Bounded(e.position)), config);
                search.begin(spec(None, RootPolicy::Interior)).unwrap();
                run(&mut search, 4, &mut Inner(Heuristic));
                let o = search.outcome();
                (o.stop_reason(), o.bounds(), o.played_action())
            };
            assert_eq!(stop, Some(StopReason::Solved));
            let best = e.moves.iter().map(|&(_, v)| v).max().unwrap();
            let root = f64::from(if e.position.to_move == 0 { best } else { -best });
            let (lo, hi) = bounds.unwrap();
            assert!(lo <= root && root <= hi);
            assert!(e.optimal(played.unwrap()), "position {index}, keys {keyed}");
        }
    }
}

/// The first player to move, with an immediate win at 2 and other moves that do not win at once.
fn win_in_one() -> TicTacToe {
    let mut p = TicTacToe::default();
    for m in [0, 3, 1, 4] {
        p.play(m);
    }
    p
}

#[test]
fn a_proven_win_prunes_the_untouched_actions() {
    let mut search = Search::new(Bounded(win_in_one()), Config::default());
    search
        .begin(spec(Some(50), RootPolicy::Halving { candidates: 5 }))
        .unwrap();
    run(&mut search, 1, &mut crate::_testing::Hashed);
    let outcome = search.outcome();
    assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
    assert_eq!(outcome.played_action(), Some(2));
    // The target is the proven move alone, not the untouched ones that the priors favor.
    for (action, p) in outcome.improved_policy() {
        assert_eq!(p, if action == 2 { 1.0 } else { 0.0 }, "{action}");
    }
}

#[test]
fn a_solved_root_stays_solved_after_a_reset() {
    let mut search = Search::new(Bounded(win_in_one()), Config::default());
    search.begin(spec(None, RootPolicy::Interior)).unwrap();
    run(&mut search, 1, &mut Uniform);
    for statistics in [Statistics::Reset, Statistics::Keep] {
        search
            .begin(Spec {
                statistics,
                ..spec(Some(20), RootPolicy::Interior)
            })
            .unwrap();
        run(&mut search, 1, &mut Uniform);
        let outcome = search.outcome();
        assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
        assert_eq!(outcome.played_action(), Some(2));
        let win = outcome
            .actions()
            .into_iter()
            .find(|a| a.action == 2)
            .unwrap();
        assert_eq!(win.value, Some(ZeroSum(1.0)));
    }
}

#[test]
fn an_excluded_proof_does_not_solve_the_root() {
    let mut search = Search::new(Bounded(win_in_one()), Config::default());
    search.begin(spec(None, RootPolicy::Interior)).unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
    search
        .begin(Spec {
            exclude: vec![2],
            ..spec(Some(200), RootPolicy::Interior)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    let outcome = search.outcome();
    assert_ne!(outcome.played_action(), Some(2));
    // Without the win, the second player draws at best by blocking at 2.
    let mut next = win_in_one();
    next.play(outcome.played_action().unwrap());
    assert!(next.minimax() <= 0);
}
