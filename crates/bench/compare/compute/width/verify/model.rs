//! Estimate the payoff of uniform play from sampled games.

use super::{Othello, Rng, draw};
use std::time::Instant;

pub const WIDTH: usize = 16;
pub type Row = [f64; WIDTH];
pub const CORNERS: u64 = 0x8100000000000081;

fn features(board: &Othello) -> Row {
    let a = board.own;
    let b = board.opp;
    let delta = |mask: u64| f64::from((a & mask).count_ones()) - f64::from((b & mask).count_ones());
    let mut other = *board;
    other.own = b;
    other.opp = a;
    let m = f64::from(board.move_mask().count_ones());
    let n = f64::from(other.move_mask().count_ones());
    let raw = [
        1.0,
        delta(u64::MAX) / 16.,
        delta(CORNERS),
        delta(0x4281000000008142) / 2.,
        delta(0x0042000000004200),
        delta(0x3c0081818181003c) / 4.,
        (m - n) / 8.,
        delta(0x003c424242423c00) / 4.,
    ];
    let t = f64::from((a | b).count_zeros()) / 16. - 1.0;
    std::array::from_fn(|i| if i < 8 { raw[i] } else { raw[i - 8] * t })
}

pub fn predict(board: &Othello, weights: &Row) -> f64 {
    let x = features(board);
    let q: f64 = x.iter().zip(weights).map(|(a, b)| a * b).sum();
    let value = q.clamp(-1., 1.);
    if board.to_move == 0 { value } else { -value }
}

pub fn fit(seed: u64) {
    let start = Instant::now();
    let mut sums = [[0.0; WIDTH + 1]; WIDTH];
    let mut rng = Rng::new(seed);
    let mut steps = 0_u64;
    for _ in 0..131_072 {
        let (mut board, _, spent) = draw((8 + rng.next_u64() % 17) as u32, rng.next_u64());
        steps += spent;
        let mover = board.to_move;
        let x = features(&board);
        while !board.is_over() {
            board.play(board.pick(rng.next_u64()));
            steps += 1;
        }
        let y = f64::from(board.result_for(mover));
        for i in 0..WIDTH {
            for j in 0..WIDTH {
                sums[i][j] += x[i] * x[j];
            }
            sums[i][WIDTH] += x[i] * y;
        }
    }
    for (i, row) in sums.iter_mut().enumerate() {
        row[i] += 8.;
    }
    let mut system = sums;
    for i in 0..WIDTH {
        let pivot = system[i][i];
        assert!(pivot > 0.);
        for x in &mut system[i] {
            *x /= pivot;
        }
        let row = system[i];
        for (j, target) in system.iter_mut().enumerate() {
            if j != i {
                let scale = target[i];
                for (a, b) in target.iter_mut().zip(row) {
                    *a -= scale * b;
                }
            }
        }
    }
    let ns = start.elapsed().as_nanos();
    println!("{seed} {steps} {ns}");
    for row in system {
        print!("{} ", row[WIDTH]);
    }
    println!();
    for row in sums {
        for p in row {
            print!("{p} ");
        }
        println!();
    }
}
