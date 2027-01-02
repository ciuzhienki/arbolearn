//! Compare a forward expansion to the exact recursive calculation on stdin.

mod estimator;
mod pairs;
use estimator::{Packet, Read};
use pairs::Pairs;
use std::io::BufRead;

fn main() {
    let (mut rows, mut slots) = (0, 0);
    let mut largest = 0_f64;
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let n: usize = fields.next().unwrap().parse().unwrap();
        let k: usize = fields.next().unwrap().parse().unwrap();
        let s = fields.next().unwrap().parse().unwrap();
        let mut vector = || {
            (0..n)
                .map(|_| fields.next().unwrap().parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let p = vector();
        let all = vector();
        let student = vector();
        let want: [_; 7] = std::array::from_fn(|_| vector());
        let mut lists = Vec::new();
        for _ in 0..k {
            let size: usize = fields.next().unwrap().parse().unwrap();
            lists.push(
                (0..size)
                    .map(|_| fields.next().unwrap().parse::<usize>().unwrap())
                    .collect::<Vec<_>>(),
            );
        }
        assert!(fields.next().is_none());
        let mut paid: Vec<_> = lists.iter().flatten().copied().collect();
        paid.sort_unstable();
        paid.dedup();
        let x = paid.iter().map(|&i| all[i]).collect::<Vec<_>>();
        for pos in lists.iter_mut().flatten() {
            *pos = paid.binary_search(pos).unwrap();
        }
        let packet = Packet {
            p: &p,
            student: &student,
            s,
            paid: &paid,
            x: &x,
            lists: &lists,
        };
        let outputs = [
            packet.estimate(Read::One),
            packet.estimate(Read::Average),
            packet.estimate(Read::Impute),
            packet.inverse(),
            packet.pairs(Pairs::First),
            packet.pairs(Pairs::Average),
            packet.pairs(Pairs::Prior),
        ];
        for (mode, (y, reference)) in outputs.iter().zip(&want).enumerate() {
            if mode != 3 {
                assert!((y.iter().sum::<f64>() - 1.).abs() < 2e-13);
                let limit = if mode < 3 {
                    1. - s
                } else {
                    (1. - s * s) / (1. + s * s)
                };
                assert!(y.iter().map(|y| (-y).max(0.)).sum::<f64>() <= limit + 2e-13);
            }
            for (&actual, &expected) in y.iter().zip(reference) {
                let delta = (actual - expected).abs();
                assert!(
                    delta < 2e-13 * expected.abs().max(1.),
                    "{rows} {mode} {actual} {expected}"
                );
                slots += 1;
                largest = largest.max(delta);
            }
        }
        rows += 1;
    }
    assert!(rows > 0);
    println!("{rows} packets, {slots} coordinates, maximum absolute difference {largest:e}");
}
