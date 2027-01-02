//! Solve each request from its boards. The last process produces full labels after serving its final request.
#[allow(
    dead_code,
    clippy::manual_isolate_lowest_one,
    clippy::new_without_default
)]
#[path = "../../../src/othello/board.rs"]
pub mod board;
pub use board::{Move, Othello, PASS};
#[path = "../../../src/othello/solver.rs"]
mod solver;

use solver::Solver;
use std::{hint::black_box, io, time::Instant};

fn parse(index: usize, line: &str) -> Othello {
    let mut fields = line.split_ascii_whitespace();
    let p = Othello {
        own: fields.next().unwrap().parse().unwrap(),
        opp: fields.next().unwrap().parse().unwrap(),
        to_move: fields.next().unwrap().parse().unwrap(),
        passes: fields.next().unwrap().parse().unwrap(),
    };
    assert!(fields.next().is_none() && p.to_move <= 1 && p.passes == 0);
    assert_eq!(p.own & p.opp, 0);
    assert_eq!(
        (p.own | p.opp).count_zeros(),
        if index < 64 { 4 } else { 8 }
    );
    assert!(p.move_mask().count_ones() >= 2);
    p
}

// Retain the first optimum and stop on the first win. A move changes the perspective even when its reply is a forced pass.
fn request(boards: &[Othello]) -> Vec<(Move, i32, u32)> {
    let mut engine = Solver::default();
    boards
        .iter()
        .map(|position| {
            let mut moves = position.move_mask();
            let (mut chosen, mut best, mut tried) = (PASS, -2, 0);
            while moves != 0 && best < 1 {
                let action = moves.trailing_zeros() as Move;
                moves &= moves - 1;
                let mut child = *position;
                child.play(action);
                tried += 1;
                let value = -engine.value(&child);
                if value > best {
                    (chosen, best) = (action, value);
                }
            }
            (chosen, best, tried)
        })
        .collect()
}

fn main() {
    let [id]: [String; 1] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let trial = id.parse::<usize>().unwrap();
    assert!(trial < 6);
    let boards: Vec<_> = io::stdin()
        .lines()
        .enumerate()
        .map(|(i, row)| parse(i, &row.unwrap()))
        .collect();
    assert_eq!(boards.len(), 128);
    let mut first = vec![(1, 0), (1, 64), (32, 0), (32, 64)];
    let mut warm = (0..128)
        .step_by(4)
        .map(|i| (1, i))
        .chain((0..128).step_by(32).map(|i| (32, i)))
        .collect::<Vec<_>>();
    if trial % 2 != 0 {
        first.reverse();
        warm.reverse();
    }
    let mut report = Vec::with_capacity(first.len() + warm.len());
    for (phase, requests) in [("first", first), ("warm", warm)] {
        for (n, start) in requests {
            let roots = &boards[start..start + n];
            let now = Instant::now();
            let actions = black_box(request(black_box(roots)));
            let ns = now.elapsed().as_nanos();
            report.push((phase, n, start, ns, actions));
        }
    }
    println!("P {trial}");
    for (phase, n, start, ns, actions) in report {
        print!("Q {phase} {n} {start} {ns}");
        for (action, value, tried) in actions {
            print!(" {action}:{value}:{tried}");
        }
        println!();
    }
    if trial == 5 {
        let now = Instant::now();
        let labels = boards.iter().map(solver::values).collect::<Vec<_>>();
        let ns = now.elapsed().as_nanos();
        println!("L {ns}");
        for (i, (p, row)) in boards.iter().zip(labels).enumerate() {
            print!("V {i} {} {} {} {}", p.own, p.opp, p.to_move, p.passes);
            for (action, value) in row {
                print!(" {action}:{value}");
            }
            println!();
        }
    }
}
