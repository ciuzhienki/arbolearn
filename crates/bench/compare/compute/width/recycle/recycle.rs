//! Save every paid prefix. The offline reviewer supplies independent game labels.

#[allow(dead_code, reason = "The board module exports other experiments.")]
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
    search::{Config, Interior, Search, StopReason, Transform},
};
use hex::Hex;
use shared::othello::{Move, Othello, policy, solver::Solver};
use std::{
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
include!(env!("SUPPORT"));

fn digit(value: f64) -> Result<u8> {
    match value {
        -1.0 => Ok(0),
        0.0 => Ok(1),
        1.0 => Ok(2),
        _ => Err("nonintegral action bound".into()),
    }
}

fn search<G>(log: &mut String, board: G, seed: u64, leaf: u64, arm: u8) -> Result<()>
where
    G: Game<Action = u8, Utility = ZeroSum> + Copy,
    Leaves: Evaluator<G>,
{
    let mut start = Instant::now();
    let b = if arm < 2 { 32_u32 } else { 64 };
    let plan = if arm % 2 == 1 { 3 * b / 2 } else { b };
    let mover = board.to_move();
    let mut tree = Search::new(
        board,
        Config {
            seed,
            interior: Interior::Tracking,
            transform: Transform::Standardized,
            ..Config::default()
        },
    );
    tree.begin(policy::policy(plan, Interior::Tracking))?;
    let mut leaves = Leaves {
        seed: leaf,
        ..Leaves::default()
    };
    let mut frozen = None;
    let mut bounds = String::with_capacity(9);
    let mut ns = 0;
    for cap in b..=plan {
        driver::single_until(&mut tree, &mut leaves, 1, |o| o.visits().1 >= cap.into())?;
        let out = tree.outcome();
        let action = out.played_action().ok_or("no recommendation")?;
        let old = *frozen.get_or_insert(action);
        let (visits, added) = out.visits();
        let stop = match out.stop_reason() {
            Some(StopReason::Solved) if visits <= cap.into() => 'S',
            Some(StopReason::Budget) if cap == plan && visits == cap.into() => 'B',
            None if cap < plan && visits == cap.into() => 'P',
            other => return Err(format!("invalid stop {other:?}").into()),
        };
        if visits != added || tree.in_flight() != 0 {
            return Err("unsettled search".into());
        }
        bounds.clear();
        let mut estimate = None;
        for edge in out.allowed_edges() {
            let (lo, hi) = edge.bounds_for(mover).unwrap_or((-1.0, 1.0));
            bounds.push(char::from(b'0' + 3 * digit(lo)? + digit(hi)?));
            if old == edge.action {
                estimate = edge.value().map(|v| v.of(mover));
            }
        }
        let q = estimate.ok_or("original move missing value")?;
        if !(-1.000000001..=1.000000001).contains(&q) {
            return Err("estimate outside payoff range".into());
        }
        let score = (q * 1e6).round() as i32;
        ns += start.elapsed().as_nanos();
        writeln!(
            log,
            "D\t{arm}\t{stop}\t{visits}\t{}\t{}\t{action}\t{bounds}\t{score}\t{ns}",
            leaves.rows, leaves.plies
        )?;
        if stop == 'S' {
            break;
        }
        start = Instant::now();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_pauses_leave_the_final_decision_unchanged() -> Result<()> {
        for arm in [1, 3] {
            for i in 0..48 {
                let (board, _) = draw(5, i);
                let mut text = String::new();
                search(&mut text, board, 17, i, arm)?;
                let last = text.lines().last().unwrap().split('\t').collect::<Vec<_>>();
                let b = if arm == 1 { 32 } else { 64 };
                let mut tree = Search::new(
                    board,
                    Config {
                        seed: 17,
                        ..Config::default()
                    },
                );
                tree.begin(policy::policy(3 * b / 2, Interior::Tracking))?;
                let mut leaves = Leaves {
                    seed: i,
                    ..Leaves::default()
                };
                driver::single(&mut tree, &mut leaves, 1, || false)?;
                let out = tree.outcome();
                assert_eq!(out.visits().0, last[3].parse::<u64>()?);
                assert_eq!(leaves.rows, last[4].parse::<u32>()?);
                assert_eq!(leaves.plies, last[5].parse::<u32>()?);
                assert_eq!(out.played_action(), Some(last[6].parse::<u8>()?));
            }
        }
        Ok(())
    }

    #[test]
    fn every_interval_contains_the_truth_in_mover_coordinates() -> Result<()> {
        for task in ["5", "9", "hex"] {
            let mut solver = Solver::default();
            for id in 0..16 {
                let mut bytes = Vec::new();
                collect(
                    &format!("{task}\t{id}\t37\t21\t0132"),
                    &mut bytes,
                    &mut solver,
                )?;
                let text = String::from_utf8(bytes)?;
                let mut rows = text.lines();
                let labels = rows
                    .next()
                    .unwrap()
                    .split('\t')
                    .next_back()
                    .unwrap()
                    .split(',')
                    .map(|s| s.split_once(':').unwrap().1.parse::<i32>().unwrap() + 1)
                    .collect::<Vec<_>>();
                for line in rows {
                    let field = line.split('\t').nth(7).unwrap();
                    assert_eq!(field.len(), labels.len());
                    for (&value, code) in labels.iter().zip(field.bytes()) {
                        let n = i32::from(code - b'0');
                        assert!(n / 3 <= value && value <= n % 3);
                    }
                }
            }
        }
        assert!(digit(0.5).is_err());
        Ok(())
    }
}
