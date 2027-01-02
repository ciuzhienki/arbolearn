//! Two deliberately selected failures of a guard against turning wins into losses.

#[allow(dead_code, reason = "Other studies use the rest of these adapters.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
pub use arbolearn::game;
#[path = "../schedule/hex.rs"]
mod hex;

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, Utility, ZeroSum},
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Search, Transform},
};
use hex::Hex;
use shared::othello::{Move, Othello, PASS, policy, solver::Solver};
include!(env!("ADAPTERS"));

// Prove or refute the original mover's threshold. Exhaustion never proves either answer.
fn force<G>(mut game: G, a: u8, mover: u8, goal: f64, left: &mut u32) -> Option<bool>
where
    G: Game<Action = u8, Utility = ZeroSum> + Copy,
{
    *left = left.checked_sub(1)?;
    game.play(a);
    if let Some(v) = game.outcome() {
        return Some(v.of(mover) >= goal);
    }
    let maximize = game.to_move() == mover;
    let mut next = Vec::new();
    game.legal_actions(&mut next);
    assert!(!next.is_empty());
    for child in next {
        if force(game, child, mover, goal, left)? == maximize {
            return Some(maximize);
        }
    }
    Some(!maximize)
}

fn decisions<G>(game: G, seed: u64, leaf: u64, b: u32) -> [u8; 3]
where
    G: Game<Action = u8, Utility = ZeroSum> + Copy,
    Leaves: Evaluator<G>,
{
    assert!(matches!(b, 32 | 64));
    let mover = game.to_move();
    let mut tree = Search::new(
        game,
        Config {
            seed,
            interior: Interior::Tracking,
            transform: Transform::Standardized,
            ..Config::default()
        },
    );
    let plan = policy::policy(3 * b / 2, Interior::Tracking);
    assert!(matches!(plan.root, RootPolicy::Halving { candidates: 16 }));
    assert!(matches!(plan.noise, Noise::Zero));
    tree.begin(plan).unwrap();
    let mut leaves = Leaves {
        seed: leaf,
        ..Leaves::default()
    };
    driver::single_until(&mut tree, &mut leaves, 1, |s| s.visits().1 >= u64::from(b)).unwrap();
    let bounds = |tree: &Search<G>, total: u32| {
        let view = tree.outcome();
        assert_eq!(view.visits().1, u64::from(total));
        view.allowed_edges()
            .map(|e| (e.action, e.bounds_for(mover).unwrap_or((-1., 1.))))
            .collect::<Vec<_>>()
    };
    let first = bounds(&tree, b);
    let original = tree.outcome().played_action().unwrap();
    driver::single(&mut tree, &mut leaves, 1, || false).unwrap();
    let result = tree.outcome();
    let candidate = result.played_action().unwrap();
    assert_ne!(original, candidate);
    // Neither readout already proves a side of the guard for these examples.
    for edges in [first, bounds(&tree, 3 * b / 2)] {
        let lookup = |action| {
            edges
                .iter()
                .find(|e| e.0 == action)
                .expect("excluded action")
                .1
        };
        assert!(lookup(candidate).0 < 0. && lookup(original).1 > 0.);
    }
    let mut steps = 16 * b;
    let accept = force(game, candidate, mover, 0., &mut steps) == Some(true) || {
        steps += 16 * b;
        force(game, original, mover, 1., &mut steps) == Some(false)
    };
    [
        original,
        candidate,
        if accept { candidate } else { original },
    ]
}

// With nine empty squares each remaining cell needs one base-three digit.
struct End {
    memo: [i8; 19683],
    place: [usize; 25],
    edges: usize,
}

impl End {
    fn start(mut empty: u32) -> Self {
        let mut place = [0; 25];
        let mut weight = 1;
        while empty != 0 {
            place[empty.trailing_zeros() as usize] = weight;
            weight *= 3;
            empty &= empty - 1;
        }
        assert_eq!(weight, 19683);
        Self {
            memo: [0; 19683],
            place,
            edges: 0,
        }
    }

    fn wins(&mut self, vertical: u32, empty: u32, key: usize, turn: bool) -> bool {
        let known = self.memo[key];
        if known != 0 {
            return known > 0;
        }
        // A connection survives every completion. The winner is unique on a full board.
        let won = if empty == 0 {
            connects(vertical, TOP, BOTTOM) == turn
        } else {
            self.first_win(vertical, empty, key, turn).is_some()
        };
        self.memo[key] = if won { 1 } else { -1 };
        won
    }

    fn first_win(&mut self, vertical: u32, empty: u32, key: usize, turn: bool) -> Option<u8> {
        let mut choices = empty;
        while choices != 0 {
            self.edges += 1;
            let square = choices.trailing_zeros();
            let bit = 1 << square;
            choices ^= bit;
            let next = key + self.place[square as usize] * if turn { 1 } else { 2 };
            let after = if turn { vertical | bit } else { vertical };
            if !self.wins(after, empty ^ bit, next, !turn) {
                return Some(square as u8);
            }
        }
        None
    }
}

fn main() {
    // A full board still needs two charged passes under the project rules.
    let full = Othello {
        own: u64::MAX,
        opp: 0,
        to_move: 0,
        passes: 0,
    };
    let mut one = 1;
    let mut two = 2;
    assert_eq!(force(full, PASS, 0, 1., &mut one), None);
    assert_eq!(force(full, PASS, 0, 1., &mut two), Some(true));
    assert_eq!(two, 0);
    let (board, _) = draw(9, 17_918_499_307_904_590_825);
    let choices = decisions(
        board,
        12_570_492_818_399_470_223,
        4_597_598_705_825_404_122,
        64,
    );
    assert_eq!(choices, [15, 3, 3]);
    let scores = Solver::default().values(&board);
    assert!(scores.contains(&(15, 1)) && scores.contains(&(3, 0)));

    let (board, _) = hex::draw(14_156_692_092_722_077_134);
    let choices = decisions(
        board,
        9_807_687_302_015_167_140,
        14_092_624_736_778_169_468,
        32,
    );
    assert_eq!(choices, [2, 21, 2]);
    let scores = hex::values(&board);
    assert!(scores.contains(&(2, -1)) && scores.contains(&(21, 1)));
    assert_eq!(board.n, 5);
    assert_eq!(board.to_move(), 0);
    let (own, opp) = hex::masks(&board);
    let empty = ALL ^ (own as u32 | opp as u32);
    let mut end = End::start(empty);
    assert_eq!(end.first_win(own as u32, empty, 0, true), Some(21));
    assert_eq!(end.edges, 9_347);
    assert!(end.edges <= 19_107);
    println!("Verified a win lost to a draw and a rejected win");
}
