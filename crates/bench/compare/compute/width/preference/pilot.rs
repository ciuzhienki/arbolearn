//! Replay the development tapes with the published veto simulator.
use arbolearn::rng::Rng;
use shared::othello::{Move, Othello};
use std::fmt::Write;
use std::io::{self, BufRead};
use std::time::Instant;

#[allow(dead_code, reason = "The pilot only plays the archived boards.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
include!(env!("BLOCKS"));

fn main() -> Result<()> {
    for line in io::stdin().lock().lines() {
        let [pool, slot, own, opp, base, proposal, trial, prior] = line?
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<std::result::Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "pilot job width")?;
        let board = Othello {
            own,
            opp,
            to_move: 0,
            passes: 0,
        };
        let pair = [Move::try_from(base)?, Move::try_from(proposal)?];
        let mut row = format!("{pool} {slot}");
        for law in 0..2 {
            let mut log = String::new();
            history(&mut log, prior + law, law as usize)?;
            for count in log.split_whitespace().skip(3).take(2) {
                write!(row, " {count}")?;
            }
            for k in 0..4 {
                let (n, gain, _) = block(board, pair, trial + 4 * law + k, law == 1);
                write!(row, " {n} {gain}")?;
            }
        }
        println!("{row}");
    }
    Ok(())
}
