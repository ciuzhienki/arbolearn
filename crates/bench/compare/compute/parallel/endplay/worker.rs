//! Run one request at a time. Keep model weights across requests, never search results.

#[allow(
    dead_code,
    clippy::new_without_default,
    clippy::manual_isolate_lowest_one
)]
#[path = "../../../src/othello/board.rs"]
pub mod board;
pub use board::{Move, Othello, PASS};
pub mod flat;
pub mod interface;
mod network;
pub mod recursive;
#[allow(dead_code)]
#[path = "../../../src/othello/solver.rs"]
mod solver;
pub mod tree;

#[cfg(test)]
#[path = "worker_test.rs"]
mod tests;

use crate::{
    interface::{Decision, Predict, terminal},
    network::{Model, Provider, Work},
};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};

fn position(line: &str) -> Othello {
    let mut fields = line.split_ascii_whitespace();
    let board = Othello {
        own: fields.next().unwrap().parse().unwrap(),
        opp: fields.next().unwrap().parse().unwrap(),
        to_move: fields.next().unwrap().parse().unwrap(),
        passes: fields.next().unwrap().parse().unwrap(),
    };
    assert!(fields.next().is_none());
    assert!(!terminal(board) && board.to_move <= 1 && board.passes <= 1);
    assert_eq!(board.own & board.opp, 0);
    let mut legal = Vec::new();
    board.legal_moves(&mut legal);
    assert!(legal.len() >= 2, "a decision requires two legal actions");
    board
}

fn enumerate(boards: &[Othello], early: bool) -> Vec<Vec<(Move, i32)>> {
    let mut solver = solver::Solver::default();
    boards
        .iter()
        .map(|board| {
            if !early {
                return solver.values(board);
            }
            let mut moves = Vec::new();
            board.legal_moves(&mut moves);
            let mut best = (PASS, -2);
            for action in moves {
                let mut child = *board;
                child.play(action);
                let v = -solver.value(&child);
                if v > best.1 {
                    best = (action, v);
                    if v == 1 {
                        break;
                    }
                }
            }
            vec![best]
        })
        .collect()
}

fn play(
    p: &mut Provider<'_>,
    boards: &[Othello],
    seeds: &[u64],
    name: &str,
    budget: usize,
    cap: usize,
) -> Vec<Decision> {
    assert!(cap > 0);
    let roots = p.batch(boards);
    assert!(roots.iter().all(|r| r.legal.len() >= 2));
    match name {
        "Z" | "A" | "F4" | "F8" => {
            if name.starts_with('F') {
                assert!(budget.is_multiple_of(8));
            }
            flat::decide(p, &roots, seeds, name, budget, cap)
        }
        "K25" | "K1" => {
            let c = if name == "K25" { 0.25 } else { 1. };
            recursive::decide(p, &roots, seeds, c, budget, cap)
        }
        _ => {
            assert_eq!(cap, 1);
            tree::decide(p, &roots, seeds, name, budget)
        }
    }
}

fn query<W: Write>(out: &mut W, model: &Model, data: &[Othello], line: &str) -> io::Result<()> {
    let [id, name, budget, cap, start, n, seed, audit]: [&str; 8] = line
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let start: usize = start.parse().unwrap();
    let n: usize = n.parse().unwrap();
    assert!(n > 0);
    let boards = &data[start..start.checked_add(n).unwrap()];
    let budget = budget.parse().unwrap();
    let cap = cap.parse().unwrap();
    let seed = seed.parse::<u64>().unwrap();
    let audit = audit.parse::<bool>().unwrap();
    if name == "L" || name == "D" {
        let begin = Instant::now();
        let labels = enumerate(boards, name == "D");
        let ns = begin.elapsed().as_nanos();
        writeln!(out, "E\t{id}\t{ns}")?;
        for (i, row) in labels.into_iter().enumerate() {
            for (action, wdl) in row {
                writeln!(out, "L\t{id}\t{}\t{action}\t{wdl}", i + start)?;
            }
        }
    } else if name == "X" {
        let mut x = Vec::new();
        boards.iter().for_each(|&b| network::encode(b, &mut x));
        for (i, row) in model.scores(&x).as_chunks::<66>().0.iter().enumerate() {
            write!(out, "X\t{id}\t{}", i + start)?;
            for v in row {
                write!(out, "\t{v}")?;
            }
            writeln!(out)?;
        }
    } else {
        let seeds: Vec<u64> = (start..start + n)
            .map(|i| seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let begin = Instant::now();
        let mut p = Provider {
            model,
            work: Work {
                seen: audit.then(Default::default),
                ..Work::default()
            },
        };
        let results = play(&mut p, boards, &seeds, name, budget, cap);
        let ns = begin.elapsed().as_nanos();
        let Work {
            waves,
            terminal,
            calls,
            model_ns,
            seen,
        } = p.work;
        assert_eq!(results.len(), n);
        assert_eq!(
            calls.iter().sum::<usize>() + terminal,
            n + results
                .iter()
                .map(|row| row.transitions as usize)
                .sum::<usize>()
        );
        let unique = seen.map_or(0, |s| s.len());
        write!(
            out,
            "Q\t{id}\t{ns}\t{waves}\t{terminal}\t{model_ns}\t{unique}"
        )?;
        for m in calls {
            write!(out, "\t{m}")?;
        }
        writeln!(out)?;
        for (i, d) in results.into_iter().enumerate() {
            let mut moves = Vec::new();
            boards[i].legal_moves(&mut moves);
            assert!(moves.contains(&d.action));
            assert!(d.transitions as usize <= if name == "A" { moves.len() } else { budget });
            write!(
                out,
                "R\t{id}\t{}\t{}\t{}\t{}\t{}",
                i + start,
                d.action,
                d.value,
                d.transitions,
                d.depth
            )?;
            for a in moves {
                let j = usize::from(a);
                write!(out, "\t{a}:{}:{}", d.policy[j], d.counts[j])?;
            }
            writeln!(out)?;
        }
    }
    writeln!(out, "END\t{id}")?;
    out.flush()
}

fn main() -> io::Result<()> {
    let [_, backend, weights, input]: [String; 4] =
        std::env::args().collect::<Vec<_>>().try_into().unwrap();
    let data = std::fs::read_to_string(input)?
        .lines()
        .map(position)
        .collect::<Vec<_>>();
    let begin = Instant::now();
    let model = Model::load(&backend, &weights);
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "READY\t{}\t{}", data.len(), begin.elapsed().as_nanos())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        query(&mut out, &model, &data, &line?)?;
    }
    Ok(())
}
