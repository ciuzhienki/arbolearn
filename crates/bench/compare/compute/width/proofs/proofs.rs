//! Compare a forecast with fixed schedules and record the visits to each move.

#[allow(dead_code, reason = "Other comparison settings use these adapters.")]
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

struct Forecast {
    leaves: Leaves,
    cache: Vec<(u128, Evaluated<u8, ZeroSum>)>,
    trace: String,
}

impl Forecast {
    fn new(seed: u64) -> Self {
        Self {
            leaves: Leaves {
                seed,
                ..Leaves::default()
            },
            cache: Vec::new(),
            trace: String::new(),
        }
    }

    fn plan<G>(&mut self, board: G) -> u32
    where
        G: Game<Action = u8, Utility = ZeroSum> + Copy,
        Leaves: Evaluator<G>,
    {
        let mut moves = Vec::new();
        board.legal_actions(&mut moves);
        if moves.len() <= 2 {
            return 64;
        }
        let target = (3 * moves.len()).div_ceil(4);
        let mut wins = 0;
        let mut row = Vec::new();
        for (i, &action) in moves.iter().enumerate() {
            let mut child = board;
            child.play(action);
            if child.outcome().is_some() {
                self.trace.push('T');
                return 64;
            }
            self.leaves.evaluate(&[&child], &mut row);
            let predicted = row.pop().expect("one forecast");
            let score = predicted.value.of(board.to_move());
            self.trace.push(if score > 0.0 {
                'W'
            } else if score < 0.0 {
                'L'
            } else {
                'D'
            });
            self.cache.push((child.key().expect("game key"), predicted));
            wins += usize::from(score > 0.0);
            if wins >= target {
                return 96;
            }
            if wins + moves.len() - i - 1 < target {
                return 64;
            }
        }
        unreachable!("last probe determines the plan")
    }
}

impl<G> Evaluator<G> for Forecast
where
    G: Game<Action = u8, Utility = ZeroSum>,
    Leaves: Evaluator<G>,
{
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        for &board in batch {
            if !self.cache.is_empty()
                && let Some(i) = self
                    .cache
                    .iter()
                    .position(|(key, _)| Some(*key) == board.key())
            {
                out.push(self.cache.swap_remove(i).1);
            } else {
                self.leaves.evaluate(&[board], out);
            }
        }
    }
}

fn search<G>(log: &mut String, board: G, seed: u64, leaf: u64, arm: u8) -> Result<()>
where
    G: Game<Action = u8, Utility = ZeroSum> + Copy,
    Leaves: Evaluator<G>,
{
    let start = Instant::now();
    let mut eval = Forecast::new(leaf);
    let plan = match arm {
        0 => 64,
        1 => 80,
        2 => 96,
        3 => eval.plan(board),
        _ => return Err("unknown arm".into()),
    };
    let prefetched = eval.leaves.rows;
    let probe_ns = if arm == 3 {
        start.elapsed().as_nanos()
    } else {
        0
    };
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
    for cap in [64_u32, 96] {
        let begin = if cap == 64 { start } else { Instant::now() };
        driver::single_until(&mut tree, &mut eval, 1, |o| o.visits().1 >= cap.into())?;
        let out = tree.outcome();
        let action = out.played_action().ok_or("no recommendation")?;
        let elapsed = begin.elapsed().as_nanos();
        let (visits, added) = out.visits();
        let stop = match out.stop_reason() {
            Some(StopReason::Solved) if visits <= cap.into() => 'S',
            Some(StopReason::Budget) if cap == plan && visits == cap.into() => 'B',
            None if cap < plan && visits == cap.into() => 'P',
            reason => return Err(format!("invalid stop {reason:?}").into()),
        };
        if !eval.cache.is_empty() || tree.in_flight() != 0 || visits != added {
            return Err("unused forecast or unfinished request".into());
        }
        let (lo, hi) = out
            .action_bounds(action, board.to_move())
            .ok_or("missing bounds")?;
        let trace = if eval.trace.is_empty() {
            "-"
        } else {
            &eval.trace
        };
        write!(
            log,
            "D\t{arm}\t{plan}\t{cap}\t{stop}\t{visits}\t{}\t{}\t{action}\t{lo}\t{hi}\t{trace}\t{prefetched}\t{probe_ns}\t{elapsed}",
            eval.leaves.rows, eval.leaves.plies
        )?;
        let list = out.halving().ok_or("missing shortlist")?;
        for (a, count, _) in out.visit_counts() {
            let present = u8::from(list.survivors().any(|b| a == b));
            write!(log, "\t{a}:{count}:{present}")?;
        }
        log.push('\n');
        if arm != 2 || stop == 'S' {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_uses_the_same_rows_and_visits() -> Result<()> {
        let mut covered = [false; 3];
        for task in ["9", "hex"] {
            for line in 0..64 {
                let mut out = Vec::new();
                collect(
                    &format!("{task}\t{line}\t17\t39\t3012"),
                    &mut out,
                    &mut Solver::default(),
                )?;
                let data = String::from_utf8(out)?;
                let rows: Vec<Vec<_>> = data
                    .lines()
                    .skip(1)
                    .map(|r| r.split('\t').collect())
                    .collect();
                let guard = &rows[0];
                let fixed = &rows[if guard[2] == "64" { 1 } else { 3 }];
                assert_eq!(guard[2..11], fixed[2..11]);
                assert_eq!(guard[15..], fixed[15..]);
                covered[usize::from(guard[2] == "96")] = true;
                covered[2] |= guard[11].ends_with('T');
                assert_eq!(rows.len(), 4 + usize::from(rows[3][4] == "P"));
            }
        }
        assert_eq!(covered, [true; 3]);
        Ok(())
    }

    #[test]
    fn malformed_job_is_rejected() {
        for job in ["9\t0\t0\t0\t1111", "10\t0\t0\t0\t0123", "hex\t0\t17"] {
            assert!(collect(job, &mut Vec::new(), &mut Solver::default()).is_err());
        }
    }
}
