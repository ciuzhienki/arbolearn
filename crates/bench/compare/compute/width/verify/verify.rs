//! Search a midgame and compare two moves using independent games to completion.

#[allow(dead_code, reason = "The board module exports several other studies.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
mod model;

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Utility, ZeroSum},
    rng::Rng,
    search::{Config, Interior, Search, StopReason, Transform},
};
use shared::othello::{Move, Othello, policy};
use std::{
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn draw(empty: u32, seed: u64) -> (Othello, Vec<Move>, u64) {
    let mut rng = Rng::new(seed);
    let mut steps = 0;
    loop {
        let mut board = Othello::new();
        let mut path = Vec::new();
        while !board.is_over() && (board.own | board.opp).count_zeros() > empty {
            let mv = board.pick(rng.next_u64());
            board.play(mv);
            path.push(mv);
            steps += 1;
        }
        if !board.is_over() && board.move_mask().count_ones() >= 2 {
            return (board, path, steps);
        }
    }
}

struct Leaves<'a> {
    weights: &'a model::Row,
    rows: u32,
    model_ns: u128,
}

impl Evaluator<Othello> for Leaves<'_> {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        assert_eq!(batch.len(), 1);
        let state = batch[0];
        let mut row = Uniform::predict(state);
        let start = Instant::now();
        row.value = ZeroSum(model::predict(state, self.weights));
        self.model_ns += start.elapsed().as_nanos();
        self.rows += 1;
        out.push(row);
    }
}

fn search(
    log: &mut String,
    board: Othello,
    weights: &model::Row,
    seed: u64,
    b: u32,
) -> Result<[Move; 2]> {
    let mut start = Instant::now();
    let h = b * 3 / 2;
    let mut tree = Search::new(
        board,
        Config {
            seed,
            interior: Interior::Tracking,
            transform: Transform::Standardized,
            ..Config::default()
        },
    );
    tree.begin(policy::policy(h, Interior::Tracking))?;
    let mut leaves = Leaves {
        weights,
        rows: 0,
        model_ns: 0,
    };
    let mut actions = [0; 2];
    for (i, target) in [b, h].into_iter().enumerate() {
        driver::single_until(&mut tree, &mut leaves, 1, |o| o.visits().1 >= target.into())?;
        let out = tree.outcome();
        let (visits, added) = out.visits();
        let solved = match out.stop_reason() {
            Some(StopReason::Solved) if visits <= target.into() => true,
            Some(StopReason::Budget) if visits == h.into() => false,
            None if target < h && visits == target.into() => false,
            other => return Err(format!("bad stop {other:?}").into()),
        };
        if visits != added || tree.in_flight() != 0 {
            return Err("incomplete visit".into());
        }
        let action = out.played_action().ok_or("missing recommendation")?;
        actions[i] = action;
        let mut q = Vec::new();
        if i == 0 {
            for edge in out.allowed_edges() {
                let score = edge
                    .value()
                    .map(|v| (v.of(board.to_move) * 1e6).round() as i32);
                q.push((edge.action, edge.visits, score.unwrap_or(-2_000_000)));
            }
        }
        let ns = start.elapsed().as_nanos();
        write!(
            log,
            "P {b} {target} {visits} {} {action} {} {ns} {}",
            leaves.rows,
            u8::from(solved),
            leaves.model_ns
        )?;
        for (a, n, score) in q {
            write!(log, " {a}:{n}:{score}")?;
        }
        log.push('\n');
        if solved {
            actions[1] = action;
            break;
        }
        // Both clocks restart at B. Visits and model row counts remain cumulative.
        start = Instant::now();
        leaves.model_ns = 0;
    }
    Ok(actions)
}

fn finish(mut board: Othello, mv: Move, seed: u64, corners: bool, plies: &mut u64) -> usize {
    let player = board.to_move;
    let mut rng = Rng::new(seed);
    board.play(mv);
    *plies += 1;
    while !board.is_over() {
        let word = rng.next_u64();
        let mask = if corners {
            board.move_mask() & model::CORNERS
        } else {
            0
        };
        let pick = if mask == 0 {
            board.pick(word)
        } else {
            let mut options = mask;
            for _ in 0..(word % u64::from(mask.count_ones())) {
                options &= options - 1;
            }
            options.trailing_zeros() as u8
        };
        board.play(pick);
        *plies += 1;
    }
    (1 + board.result_for(player)) as usize
}

fn games(
    log: &mut String,
    board: Othello,
    actions: [Move; 2],
    seed: u64,
    kind: usize,
) -> Result<()> {
    let mut start = Instant::now();
    let mut rng = Rng::new(seed);
    let mut count = 0_i64;
    let mut total = 0_i64;
    let stops: &[i64] = if kind == 0 {
        &[16, 32, 64, 128, 256]
    } else {
        &[1024, 4096, 16384, 65536]
    };
    for &stop in stops {
        let mut plies = 0;
        let mut hist = [0; 9];
        while count < stop {
            let tape = rng.next_u64();
            let [a, c] = actions.map(|mv| finish(board, mv, tape, kind == 2, &mut plies));
            hist[3 * a + c] += 1;
            count += 1;
            total += c as i64 - a as i64;
        }
        let ns = start.elapsed().as_nanos();
        write!(log, "V {kind} {stop} {plies} {ns}")?;
        for x in hist {
            write!(log, " {x}")?;
        }
        log.push('\n');
        if kind != 0 && (4 * total + count).pow(2) > 16 * 176 * count {
            break;
        }
        start = Instant::now();
    }
    Ok(())
}

fn collect(job: &str, weights: &model::Row, out: &mut impl Write) -> Result<()> {
    let seeds = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if seeds.len() != 9 || seeds[8] > 1 {
        return Err("wrong job shape".into());
    }
    let start = Instant::now();
    let (board, path, steps) = draw(24, seeds[0]);
    let ns = start.elapsed().as_nanos();
    let mut log = format!(
        "G {} {steps} {ns} {} {} {}",
        seeds[0],
        board.own,
        board.opp,
        board.move_mask()
    );
    for mv in path {
        write!(log, " {mv}")?;
    }
    log.push('\n');
    for k in [seeds[8] as usize, 1 - seeds[8] as usize] {
        let actions = search(&mut log, board, weights, seeds[1], 32 << k)?;
        if actions[0] != actions[1] {
            for kind in 0..3 {
                games(&mut log, board, actions, seeds[2 + 3 * k + kind], kind)?;
            }
        }
    }
    Ok(out.write_all(log.as_bytes())?)
}

fn main() -> Result<()> {
    let mut input = io::stdin().lock().lines();
    let header = input.next().ok_or("missing header")??;
    if let Some(seed) = header.strip_prefix("fit ") {
        model::fit(seed.parse()?);
        return Ok(());
    }
    let weights: model::Row = header
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "weight count")?;
    let mut out = BufWriter::new(io::stdout().lock());
    for line in input {
        collect(&line?, &weights, &mut out)?;
    }
    Ok(out.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_and_clipping() {
        let mut board = Othello::new();
        let mut weights = [0.; model::WIDTH];
        weights[0] = 1.5;
        assert_eq!(model::predict(&board, &weights), 1.);
        board.play(19);
        assert_eq!(model::predict(&board, &weights), -1.);
    }

    #[test]
    fn coupled_rollouts_use_the_movers_payoff_and_count_passes() {
        for seed in 1..41 {
            let b = draw(24, seed).0;
            let a = b.pick(23);
            let mut after = b;
            after.play(a);
            let result = after.rollout(&mut Rng::new(seed));
            let mut steps = 0;
            let got = finish(b, a, seed, false, &mut steps);
            assert_eq!(
                got as i32 - 1,
                if b.to_move == 0 { result } else { -result }
            );
            assert!((3..=50).contains(&steps));
        }
        let board = Othello {
            own: !3,
            opp: 2,
            to_move: 1,
            passes: 0,
        };
        let mut steps = 0;
        assert_eq!(finish(board, 0, 7, true, &mut steps), 2);
        assert_eq!(steps, 3);
    }

    #[test]
    fn a_shared_tape_never_reverses_a_move_against_itself() {
        let mut log = String::new();
        let b = draw(24, 71).0;
        games(&mut log, b, [b.pick(29); 2], 31, 2).unwrap();
        // With zero differences the first separated look is at 4,096 pairs.
        assert_eq!(log.lines().count(), 2);
        for line in log.lines() {
            for (i, n) in line.split_whitespace().skip(5).enumerate() {
                if i % 4 != 0 {
                    assert_eq!(n, "0");
                }
            }
        }
    }

    #[test]
    fn stopping_and_resuming_matches_an_uninterrupted_search() {
        let mut weights = [0.0; model::WIDTH];
        weights[2] = 0.25;
        weights[6] = 0.175;
        for seed in 1..=16 {
            let board = draw(24, seed).0;
            for b in [32, 64] {
                let mut log = String::new();
                let [_, c] = search(&mut log, board, &weights, seed, b).unwrap();
                let mut tree = Search::new(
                    board,
                    Config {
                        seed,
                        interior: Interior::Tracking,
                        transform: Transform::Standardized,
                        ..Config::default()
                    },
                );
                tree.begin(policy::policy(3 * b / 2, Interior::Tracking))
                    .unwrap();
                let mut leaves = Leaves {
                    weights: &weights,
                    rows: 0,
                    model_ns: 0,
                };
                driver::single_until(&mut tree, &mut leaves, 1, |_| false).unwrap();
                let line: Vec<_> = log
                    .lines()
                    .next_back()
                    .unwrap()
                    .split_whitespace()
                    .collect();
                assert_eq!(line[4], leaves.rows.to_string());
                assert_eq!(tree.outcome().played_action(), Some(c));
            }
        }
    }
}
