//! Eight independent, uninterrupted searches per game in a balanced order.

#[allow(
    dead_code,
    reason = "The comparison exports other policies and adapters."
)]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
pub use arbolearn::game;
mod hex;

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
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

include!(env!("OTHELLO"));

impl Evaluator<Hex> for Leaves {
    fn evaluate(&mut self, batch: &[&Hex], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        for &state in batch {
            let key = state.key().expect("missing Hex key");
            let low = Rng::new(self.seed ^ key as u64).next_u64();
            let mut rng = Rng::new(low ^ (key >> 64) as u64);
            let mut row = Uniform::predict(state);
            let mut board = *state;
            while board.winner == 0 {
                board.play(hex::pick(&board, rng.next_u64()));
                self.plies += 1;
            }
            row.value = board.outcome().expect("unfinished game");
            self.rows += 1;
            out.push(row);
        }
    }
}

fn limits(arm: u8) -> (u32, u32) {
    let b = if arm < 4 { 32 } else { 64 };
    let cap = if arm % 2 == 1 { 15 * b / 16 } else { b };
    (if arm % 4 < 2 { cap } else { 3 * b / 2 }, cap)
}

fn search<G>(log: &mut String, board: G, seed: u64, leaf: u64, arm: u8) -> Result<()>
where
    G: Game<Action = u8, Utility = ZeroSum> + Copy,
    Leaves: Evaluator<G>,
{
    let start = Instant::now();
    let (plan, cap) = limits(arm);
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
    driver::single_until(&mut tree, &mut leaves, 1, |s| s.visits().1 >= cap.into())?;
    let searched = start.elapsed().as_nanos();
    let out = tree.outcome();
    let action = out.played_action().ok_or("no recommendation")?;
    let chosen = start.elapsed().as_nanos();
    let (visits, added) = out.visits();
    let stop = match out.stop_reason() {
        Some(StopReason::Solved) if visits <= cap.into() => 'S',
        Some(StopReason::Budget) if cap == plan && visits == cap.into() => 'B',
        None if cap < plan && visits == cap.into() => 'P',
        reason => return Err(format!("unexpected stop {reason:?} after {visits}").into()),
    };
    if visits != added || tree.in_flight() != 0 {
        return Err("unsettled visits".into());
    }
    drop(tree);
    let total = start.elapsed().as_nanos();
    writeln!(
        log,
        "D\t{arm}\t{stop}\t{visits}\t{}\t{}\t{action}\t{searched}\t{chosen}\t{total}",
        leaves.rows, leaves.plies
    )?;
    Ok(())
}

fn collect(job: &str, out: &mut impl Write, solver: &mut Solver) -> Result<()> {
    let fields = job.split('\t').collect::<Vec<_>>();
    let &[task, line, seed, leaf, order] = fields.as_slice() else {
        return Err("invalid task".into());
    };
    let (line, seed, leaf) = (line.parse()?, seed.parse()?, leaf.parse()?);
    let mut check = order.as_bytes().to_vec();
    check.sort_unstable();
    if check != b"01234567" {
        return Err("invalid order".into());
    }
    let mut log = String::with_capacity(512);
    let start = Instant::now();
    let (path, (own, opp), draw_ns, values, solve_ns) = match task {
        "9" | "10" => {
            let (board, path) = draw(task.parse()?, line);
            let draw_ns = start.elapsed().as_nanos();
            for arm in order.bytes() {
                search(&mut log, board, seed, leaf, arm - b'0')?;
            }
            let solve = Instant::now();
            let values = solver.values(&board);
            (
                path,
                (board.own, board.opp),
                draw_ns,
                values,
                solve.elapsed().as_nanos(),
            )
        }
        "hex" => {
            let (board, path) = hex::draw(line);
            let draw_ns = start.elapsed().as_nanos();
            for arm in order.bytes() {
                search(&mut log, board, seed, leaf, arm - b'0')?;
            }
            let masks = hex::masks(&board);
            let solve = Instant::now();
            let values = hex::values(&board);
            (path, masks, draw_ns, values, solve.elapsed().as_nanos())
        }
        _ => return Err("unknown task".into()),
    };
    let path = path.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let values = values
        .iter()
        .map(|(a, v)| format!("{a}:{v}"))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(
        out,
        "R\t{job}\t{path}\t{own:x}\t{opp:x}\t{draw_ns}\t{solve_ns}\t{values}"
    )?;
    write!(out, "{log}")?;
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let mut solver = Solver::default();
    for line in io::stdin().lock().lines() {
        collect(&line?, &mut out, &mut solver)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizon_is_fixed_at_both_caps() {
        let expected = [
            (32, 32),
            (30, 30),
            (48, 32),
            (48, 30),
            (64, 64),
            (60, 60),
            (96, 64),
            (96, 60),
        ];
        assert_eq!((0..8).map(limits).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn order_preserves_results() -> Result<()> {
        for task in ["9", "10", "hex"] {
            let outcomes = |order: &str| -> Result<_> {
                let mut log = Vec::new();
                collect(
                    &format!("{task}\t71\t25\t49\t{order}"),
                    &mut log,
                    &mut Solver::default(),
                )?;
                let mut rows = String::from_utf8(log)?
                    .lines()
                    .skip(1)
                    .map(|r| r.split('\t').take(7).collect::<Vec<_>>().join("\t"))
                    .collect::<Vec<_>>();
                rows.sort();
                Ok(rows)
            };
            assert_eq!(outcomes("01234567")?, outcomes("76543210")?);
            assert!(outcomes("12345677").is_err());
        }
        Ok(())
    }
}
