//! Record each distinct schedule once and expose only drained readouts.

#[allow(
    dead_code,
    reason = "The comparison exports other policies and adapters."
)]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, Utility, ZeroSum},
    rng::Rng,
    search::{Config, Interior, RootPolicy, Search, StopReason, Transform},
};
use shared::othello::{Move, Othello, policy, solver::Solver};
use std::{
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn draw(empty: u32, seed: u64) -> (Othello, Vec<Move>) {
    let mut rng = Rng::new(seed);
    loop {
        let mut board = Othello::new();
        let mut moves = Vec::new();
        while !board.is_over() && (board.own | board.opp).count_zeros() > empty {
            let mv = board.pick(rng.next_u64());
            board.play(mv);
            moves.push(mv);
        }
        if !board.is_over() && board.move_mask().count_ones() >= 2 {
            return (board, moves);
        }
    }
}

#[derive(Default)]
struct Leaves {
    seed: u64,
    rows: u32,
    plies: u32,
}

// Keep one random continuation per state across the entire grid.
impl Evaluator<Othello> for Leaves {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &state in batch {
            let key = state.key().expect("missing Othello key");
            let low = Rng::new(self.seed ^ key as u64).next_u64();
            let mut rng = Rng::new(low ^ (key >> 64) as u64);
            let mut row = Uniform::predict(state);
            let mut board = *state;
            while !board.is_over() {
                board.play(board.pick(rng.next_u64()));
                self.plies += 1;
            }
            row.value = ZeroSum(f64::from(board.result_for(0)));
            self.rows += 1;
            out.push(row);
        }
    }
}

struct Trial {
    board: Othello,
    search: u64,
    leaf: u64,
}

impl Trial {
    // Cap zero labels the longer schedule, whose actual cap is 16.
    fn run(&self, log: &mut String, b: u32, cap: u32, targets: &[u32]) -> Result<()> {
        let horizon = *targets.last().ok_or("empty schedule")?;
        let mut start = Instant::now();
        let mut search = Search::new(
            self.board,
            Config {
                seed: self.search,
                interior: Interior::Tracking,
                transform: Transform::Standardized,
                ..Config::default()
            },
        );
        let mut spec = policy::policy(horizon, Interior::Tracking);
        if cap > 0 {
            spec.root = RootPolicy::Halving { candidates: cap };
        }
        search.begin(spec)?;
        let mut leaves = Leaves {
            seed: self.leaf,
            ..Leaves::default()
        };
        for &target in targets {
            driver::single_until(&mut search, &mut leaves, 1, |o| {
                o.visits().1 >= target.into()
            })?;
            let out = search.outcome();
            let action = out.played_action().ok_or("missing recommendation")?;
            let ns = start.elapsed().as_nanos();
            let (visits, added) = out.visits();
            if visits != added || search.in_flight() != 0 {
                return Err("unfinished requests".into());
            }
            let stop = match out.stop_reason() {
                Some(StopReason::Solved) if visits <= target.into() => 'S',
                Some(StopReason::Budget) if target == horizon && visits == target.into() => 'B',
                None if target < horizon && visits == target.into() => 'P',
                other => return Err(format!("unexpected stop {other:?} after {visits}").into()),
            };
            write!(
                log,
                "D\t{b}\t{cap}\t{target}\t{stop}\t{visits}\t{}\t{}\t{action}\t{ns}",
                leaves.rows, leaves.plies
            )?;
            for edge in out.allowed_edges() {
                write!(log, "\t{}:{}", edge.action, edge.visits)?;
                if cap == 0
                    && target == b / 2
                    && edge.visits > 0
                    && let Some(q) = edge.value()
                {
                    let value = q.of(self.board.to_move);
                    if !(-1.000000001..=1.000000001).contains(&value) {
                        return Err("invalid move value".into());
                    }
                    write!(log, ":{}", (value * 1e6).round() as i32)?;
                }
            }
            log.push('\n');
            if stop == 'S' {
                break;
            }
            start = Instant::now();
        }
        Ok(())
    }
}

fn collect(job: &str, out: &mut impl Write, solver: &mut Solver) -> Result<()> {
    let fields = job
        .split('\t')
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let &[empty @ 8..=10, line, search, leaf, a, b] = fields.as_slice() else {
        return Err("bad job".into());
    };
    let start = Instant::now();
    let (board, moves) = draw(empty as u32, line);
    let draw_ns = start.elapsed().as_nanos();
    let trial = Trial {
        board,
        search,
        leaf,
    };
    let mut log = String::new();
    let n = board.move_mask().count_ones();
    for (budget, mode) in [(32, a), (64, b)] {
        if !matches!(mode, 0 | 1 | 2 | 4 | 6 | 16) {
            return Err("bad width".into());
        }
        if mode != 0 {
            trial.run(
                &mut log,
                budget,
                0,
                &[budget / 4, budget / 2, budget, 3 * budget / 2],
            )?;
        }
        trial.run(&mut log, budget, 16, &[budget])?;
        for cap in [2, 4, 6] {
            if cap < n && (mode <= 1 || mode == u64::from(cap)) {
                trial.run(&mut log, budget, cap, &[budget])?;
            }
        }
    }
    let start = Instant::now();
    let values = solver.values(&board);
    let solve_ns = start.elapsed().as_nanos();
    let path = moves
        .iter()
        .map(Move::to_string)
        .collect::<Vec<_>>()
        .join(",");
    write!(
        out,
        "R\t{job}\t{path}\t{:x}\t{:x}\t{draw_ns}\t{solve_ns}",
        board.own, board.opp
    )?;
    for (mv, value) in values {
        write!(out, "\t{mv}:{value}")?;
    }
    writeln!(out, "\n{log}")?;
    Ok(())
}

fn main() -> Result<()> {
    let mut solver = Solver::default();
    let mut out = BufWriter::new(io::stdout().lock());
    for job in io::stdin().lock().lines() {
        collect(&job?, &mut out, &mut solver)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decisions(log: &str) -> Vec<String> {
        log.lines()
            .map(|line| {
                let mut fields: Vec<_> = line.split('\t').collect();
                fields.remove(9);
                fields.join("\t")
            })
            .collect()
    }

    #[test]
    fn pauses_preserve_play_and_costs() -> Result<()> {
        for seed in 0..32 {
            let trial = Trial {
                board: draw(9, seed).0,
                search: 22,
                leaf: 33,
            };
            let mut paused = String::new();
            let mut continuous = String::new();
            trial.run(&mut paused, 64, 0, &[16, 32, 64, 96])?;
            trial.run(&mut continuous, 64, 0, &[96])?;
            let endpoint = |s: &str| {
                decisions(s)
                    .pop()
                    .unwrap()
                    .split('\t')
                    .skip(4)
                    .map(String::from)
                    .collect::<Vec<_>>()
            };
            assert_eq!(endpoint(&paused), endpoint(&continuous));
        }
        Ok(())
    }

    #[test]
    fn modes_and_horizons_are_checked() {
        assert!(collect("8\t1\t2\t3\t7\t16", &mut Vec::new(), &mut Solver::default()).is_err());
        let trial = Trial {
            board: draw(8, 43).0,
            search: 10,
            leaf: 23,
        };
        assert!(trial.run(&mut String::new(), 32, 0, &[]).is_err());
    }
}
