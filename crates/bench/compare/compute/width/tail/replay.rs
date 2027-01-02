//! Two Othello decisions with and without certificates for solved leaves.

#[allow(dead_code, reason = "Other comparisons use the remaining adapters.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}

use arbolearn::{
    driver::Uniform,
    game::{Game, ZeroSum},
    rng::Rng,
    search::{Config, Interior, Noise, Proof, RootPolicy, Search, StopReason, Transform},
};
use shared::othello::{Othello, PASS, policy, solver::Solver};
use std::cell::Cell;

const B: u32 = 64;
const HEIGHT: u32 = 2 * 9 + 2;
const CAP: u32 = (B + 1) * HEIGHT + 3 * 9;

#[derive(Clone, Copy)]
struct Metered<'a>(Othello, &'a Cell<u32>);

impl Game for Metered<'_> {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        self.0.to_move
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        self.0.legal_moves(out);
    }
    fn key(&self) -> Option<u128> {
        self.0.key()
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        self.0.utility_range()
    }
    fn play(&mut self, action: u8) {
        self.1.set(self.1.get() + 1);
        self.0.play(action);
    }
}

fn empty(board: Othello) -> u32 {
    (board.own | board.opp).count_zeros()
}

// A pass then up to m placements covers an unobserved node, including the double pass.
fn ceiling(board: Othello, actions: &[u8]) -> u32 {
    let n = empty(board);
    let all = |m| (1..=m).fold(2, |f, k| 1 + k * (1 + f));
    assert!(n <= 9 && !board.is_over());
    if n == 0 {
        2 - u32::from(board.passes)
    } else if actions == [PASS] {
        if board.passes == 1 { 1 } else { all(n) }
    } else {
        actions.len() as u32 * (1 + all(n - 1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exact {
    value: i8,
    action: u8,
    length: u32,
}

fn solve(state: Metered, end: u32) -> Option<Exact> {
    if let Some(z) = state.outcome() {
        return Some(Exact {
            value: z.0 as i8,
            action: PASS,
            length: 0,
        });
    }
    let sign = if state.to_move() == 0 { 1 } else { -1 };
    let mut best = Exact {
        value: -2 * sign,
        action: PASS,
        length: 0,
    };
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    for action in actions {
        if state.1.get() >= end {
            return None;
        }
        let mut next = state;
        next.play(action);
        let Exact { value, length, .. } = solve(next, end)?;
        if value * sign > best.value * sign
            || (value == best.value && value == -sign && length + 1 > best.length)
        {
            best = Exact {
                value,
                action,
                length: length + 1,
            };
        }
        if best.value == sign {
            break;
        }
    }
    assert!(best.length > 0);
    Some(best)
}

struct Trial {
    chosen: u8,
    moves: u32,
    solved: Vec<(Othello, Exact)>,
}

fn search(board: Othello, seed: u64, leaf: u64, solve_leaves: bool, certify: bool) -> Trial {
    let paid = Cell::new(0);
    let mut tree = Search::new(
        Metered(board, &paid),
        Config {
            seed,
            interior: Interior::Tracking,
            transform: Transform::Standardized,
            ..Config::default()
        },
    );
    let plan = policy::policy(B, Interior::Tracking);
    assert!(matches!(plan.root, RootPolicy::Halving { candidates: 16 }));
    assert!(matches!(plan.noise, Noise::Zero));
    tree.begin(plan).unwrap();
    let mut requests = Vec::new();
    let mut solved = Vec::new();
    let mut root = true;
    while tree.outcome().stop_reason().is_none() {
        let done = tree.outcome().visits().1 as u32;
        let before = paid.get();
        tree.step(1, &mut requests);
        assert!(paid.get() - before <= HEIGHT);
        let Some(request) = requests.pop() else {
            continue;
        };
        assert!(requests.is_empty());
        let mut state = request.state;
        let mut row = Uniform::predict(&state);
        let reserve = if root {
            B * HEIGHT + 18
        } else {
            (B - done - 1) * HEIGHT
        };
        root = false;
        let available = CAP.checked_sub(reserve + paid.get()).unwrap();
        assert!(available >= 2 * empty(state.0) + 2 - u32::from(state.0.passes));
        let cost = ceiling(state.0, &row.actions);
        if solve_leaves && cost <= available {
            let exact = solve(state, paid.get() + cost).expect("insufficient bound");
            solved.push((state.0, exact));
            row.value = ZeroSum(f64::from(exact.value));
            if certify {
                tree.resolve_exact(
                    request.token,
                    row.as_evaluation(),
                    &Proof::decision(exact.action, exact.length),
                )
                .unwrap();
                continue;
            }
        } else {
            let key = state.key().unwrap();
            let low = Rng::new(leaf ^ key as u64).next_u64();
            let mut rng = Rng::new(low ^ (key >> 64) as u64);
            while state.outcome().is_none() {
                state.play(state.0.pick(rng.next_u64()));
            }
            row.value = state.outcome().unwrap();
        }
        tree.resolve(request.token, row.as_evaluation()).unwrap();
    }
    let out = tree.outcome();
    assert!(tree.drained() && paid.get() <= CAP);
    assert_eq!(out.stop_reason(), Some(StopReason::Budget));
    assert_eq!(out.proof(), None);
    assert_eq!(out.visits().1, u64::from(B));
    assert!(out.allowed_edges().all(|edge| edge.visits > 0));
    Trial {
        chosen: out.played_action().unwrap(),
        moves: paid.get(),
        solved,
    }
}

// Follow only optimal moves according to the independent solver. A full board still needs its passes even when the solver already knows the payoff.
fn optimal_line(oracle: &mut Solver, board: Othello, first: Option<u8>, left: u32) -> bool {
    if board.is_over() {
        return first.is_none() && left == 0;
    }
    if left == 0 {
        return false;
    }
    let best = oracle.value(&board);
    oracle.values(&board).into_iter().any(|(action, payoff)| {
        if payoff != best || first.is_some_and(|a| a != action) {
            return false;
        }
        let mut next = board;
        next.play(action);
        optimal_line(oracle, next, None, left - 1)
    })
}

fn check(seeds: [u64; 3], expected: [(u8, i32, u32); 3], count: usize, shared: usize) {
    let [draw, seed, leaf] = seeds;
    let mut rng = Rng::new(draw);
    let mut board = Othello::new();
    while empty(board) > 9 {
        board.play(board.pick(rng.next_u64()));
    }
    let runs = [
        search(board, seed, leaf, false, false),
        search(board, seed, leaf, true, false),
        search(board, seed, leaf, true, true),
    ];
    assert_eq!(runs[1].solved[0], runs[2].solved[0]);
    let common = runs[1]
        .solved
        .iter()
        .zip(&runs[2].solved)
        .take_while(|(a, b)| a == b)
        .count();
    assert_eq!(common, shared);
    assert_eq!(runs[1].solved.len(), count);
    assert_eq!(runs[2].solved.len(), count);
    // The separate alpha-beta solver is used only after the three decisions.
    let mut oracle = Solver::default();
    let truth = oracle.values(&board);
    for (run, (action, value, moves)) in runs.iter().zip(expected) {
        assert_eq!((run.chosen, run.moves), (action, moves));
        assert!(truth.contains(&(action, value)));
        for &(position, exact) in &run.solved {
            let sign = if position.to_move == 0 { 1 } else { -1 };
            let payoff = i32::from(exact.value) * sign;
            assert_eq!(oracle.value(&position), payoff);
            assert!(optimal_line(
                &mut oracle,
                position,
                Some(exact.action),
                exact.length
            ));
        }
    }
    println!("{draw} {expected:?}");
}

fn main() {
    let full = Othello {
        own: u64::MAX,
        opp: 0,
        to_move: 0,
        passes: 0,
    };
    let paid = Cell::new(0);
    assert_eq!(ceiling(full, &[PASS]), 2);
    assert!(solve(Metered(full, &paid), 1).is_none());
    assert_eq!(paid.replace(0), 1);
    assert_eq!(solve(Metered(full, &paid), 2).unwrap().length, 2);
    let mut oracle = Solver::default();
    assert!(optimal_line(&mut oracle, full, Some(PASS), 2));
    assert!(!optimal_line(&mut oracle, full, Some(PASS), 1));
    assert!(!optimal_line(&mut oracle, full, Some(PASS), 3));
    assert!(!optimal_line(&mut oracle, full, Some(0), 2));
    check(
        [
            16852290221483440213,
            15611526839523703106,
            15195716627115218787,
        ],
        [(57, 0, 738), (57, 0, 873), (54, -1, 873)],
        7,
        2,
    );
    check(
        [
            6668803206082998899,
            7927335012119003211,
            2624216152230982045,
        ],
        [(24, 1, 749), (50, -1, 1080), (24, 1, 1051)],
        9,
        3,
    );
}
