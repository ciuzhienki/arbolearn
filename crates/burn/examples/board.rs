//! Generalize from late self-play to unseen, earlier positions. Only scoring consults minimax.

use arbolearn::game;
use arbolearn::rl::planning::{GameEnv, Planner, Play};
use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};
use arbolearn::rl::{Runner, step_batch};
use arbolearn::rng::Rng;
use arbolearn_burn::planning::Encoding;
use arbolearn_burn::{Mlp, PolicyValue, default_device};
use std::collections::HashSet;

// Reuse the small exhaustive reference game from the search suite.
#[allow(clippy::indexing_slicing)]
#[path = "../../../src/_testing/tictactoe.rs"]
mod board;
use board::TicTacToe;
#[path = "board/offline.rs"]
mod offline;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
struct Planes;

impl Encoding for Planes {
    type State = TicTacToe;
    fn features(&self, state: &TicTacToe) -> Vec<f32> {
        // Occupancy is relative to the mover. The value head also needs the mover's identity.
        let mut input = Vec::with_capacity(19);
        for player in [state.to_move + 1, 2 - state.to_move] {
            input.extend(state.cells.map(|cell| f32::from(cell == player)));
        }
        input.push(if state.to_move == 0 { 1.0 } else { -1.0 });
        input
    }
    fn slot(&self, _: &TicTacToe, action: u8) -> usize {
        usize::from(action)
    }
}

fn start(rng: &mut Rng) -> TicTacToe {
    loop {
        let mut state = TicTacToe::default();
        for _ in 0..5 {
            let mut actions = Vec::new();
            state.legal_moves(&mut actions);
            if let Some(&action) = rng.index(actions.len()).and_then(|i| actions.get(i)) {
                state.play(action);
            }
        }
        if !state.is_over() {
            return state;
        }
    }
}

// Enumerate each board with four marks exactly once. No training game ever reaches these positions.
fn positions() -> Vec<TicTacToe> {
    let mut seen = HashSet::new();
    let mut boards = vec![TicTacToe::default()];
    for _ in 0..4 {
        let mut next = Vec::new();
        for board in boards {
            let mut moves = Vec::new();
            board.legal_moves(&mut moves);
            for m in moves {
                let mut child = board;
                child.play(m);
                if seen.insert(child) {
                    next.push(child);
                }
            }
        }
        boards = next;
    }
    boards
}

// Count best moves only when another legal move would strictly worsen the minimax result. Four marks means player zero is always the maximizer.
fn score(agent: &PolicyValue<Mlp, Planes>, boards: &[TicTacToe]) -> Result<(usize, usize)> {
    let predictions = agent
        .evaluator()
        .predict(&boards.iter().collect::<Vec<_>>())?;
    let mut hits = 0;
    let mut total = 0;
    for (board, prediction) in boards.iter().zip(predictions) {
        let value = |action| {
            let mut after = *board;
            after.play(action);
            after.minimax()
        };
        let best = board.minimax();
        if prediction.actions.iter().all(|&a| value(a) == best) {
            continue;
        }
        let (choice, _) = prediction
            .actions
            .into_iter()
            .zip(prediction.priors)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("missing action")?;
        hits += usize::from(value(choice) == best);
        total += 1;
    }
    Ok((hits, total))
}

fn experiment(seed: u64) -> Result<(usize, usize, usize)> {
    let device = default_device();
    let model = Mlp::new(19, 64, 11, &device, seed)?;
    let mut agent = PolicyValue::new(model, Planes, &device, 0.003)?;
    let boards = positions();
    let (before, total) = score(&agent, &boards)?;
    let mut streams = Rng::new(seed + 1);
    let mut runners = (0..32)
        .map(|_| Runner::new(GameEnv::new(start), streams.next_u64()))
        .collect::<Vec<_>>();
    let mut trainer = ReplayTrainer::new(
        ReplayConfig {
            warmup: 256,
            capacity: 4096,
            every: 32,
            updates: 6,
            batch_size: 64,
        },
        seed + 2,
    )?;
    let mut rows = Vec::new();
    for _ in 0..240 {
        let mut planner = Planner::new(agent.evaluator(), 12);
        planner.packet = 3;
        planner.play = Play::Improved;
        step_batch(&mut runners, &mut planner, &mut rows)?;
        trainer.extend(rows.drain(..));
        while trainer.update(&mut agent)?.is_some() {}
    }
    let (after, _) = score(&agent, &boards)?;
    println!(
        "Seed {seed}, {} self-play decisions, {} updates. Best move without search on unseen positions {before}/{total} before, {after}/{total} after.",
        trainer.seen(),
        trainer.completed()
    );
    Ok((before, after, total))
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--offline") => return offline::run(),
        Some(_) => return Err("expected board [--offline]".into()),
        None => {}
    }
    experiment(17)?;
    Ok(())
}

#[test]
fn learns_to_choose_moves_in_earlier_positions() -> Result<()> {
    assert_eq!(positions().len(), 756);
    for seed in [17, 61, 105] {
        let (before, after, total) = experiment(seed)?;
        assert!(
            total > 500 && after > before + total / 10,
            "seed {seed}, {before} to {after} of {total}"
        );
    }
    Ok(())
}
