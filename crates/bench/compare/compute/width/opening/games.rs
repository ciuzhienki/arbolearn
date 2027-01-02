//! Complete games, built once per engine against the same two rule implementations.

#[path = "../../../src/othello/board.rs"]
mod board;
#[allow(dead_code, reason = "The game also offers an exact solver.")]
#[path = "../../../../../../src/_testing/hex.rs"]
mod hex;
pub use arbolearn::game;
use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
    rng::Rng,
    search::{Config, Search, Spec},
};

struct Leaf {
    rng: Rng,
    rollout: bool,
    rows: u64,
}

impl<G: Game<Action = u8, Utility = ZeroSum> + Copy> Evaluator<G> for Leaf {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        let mut moves = Vec::new();
        for &root in batch {
            let mut row = Uniform::predict(root);
            if self.rollout {
                let mut state = *root;
                row.value = loop {
                    if let Some(value) = state.outcome() {
                        break value;
                    }
                    moves.clear();
                    state.legal_actions(&mut moves);
                    let k = self.rng.next_u64() % moves.len() as u64;
                    state.play(moves[k as usize]);
                };
            }
            out.push(row);
        }
        self.rows += batch.len() as u64;
    }
}

fn play<G: Game<Action = u8, Utility = ZeroSum> + Copy>(
    mut current: G,
    seed: u64,
    budget: u32,
    packet: u32,
    rollout: bool,
    actions: &mut Vec<u8>,
) -> (u64, u64) {
    let mut seeds = Rng::new(seed);
    let mut leaf = Leaf {
        rng: Rng::new(seeds.next_u64()),
        rollout,
        rows: 0,
    };
    while current.outcome().is_none() {
        let config = Config {
            seed: seeds.next_u64(),
            ..Config::default()
        };
        let mut search = Search::new(current, config);
        search.begin(Spec::halving(budget)).unwrap();
        driver::single(&mut search, &mut leaf, packet, || false).unwrap();
        let action = search.outcome().played_action().unwrap();
        current.play(action);
        actions.push(action);
        assert!(actions.len() <= 128);
    }
    (current.outcome().unwrap().0.to_bits(), leaf.rows)
}

pub fn run(case: u32, seed: u64, actions: &mut Vec<u8>) -> (u64, u64) {
    let play_hex = case % 2 == 1;
    let (budget, packet, rollout) = match case / 2 {
        0 => (8, 1, false),
        1 => (32, 1, false),
        2 => (128, 1, false),
        3 => (32, 8, false),
        4 => (16, 1, true),
        _ => panic!("unknown setting"),
    };
    if play_hex {
        play(hex::Hex::new(5), seed, budget, packet, rollout, actions)
    } else {
        play(
            board::Othello::new(),
            seed,
            budget,
            packet,
            rollout,
            actions,
        )
    }
}
