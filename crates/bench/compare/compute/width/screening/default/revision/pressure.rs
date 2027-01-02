//! Determine the work needed to cover the extra bookkeeping on a fixed grid.
use base::rl::mdp::{Branch, Mdp};
use std::{hint::black_box, time::Instant};

fn probe(n: usize, k: usize, f: usize, misses: usize, local: bool, unequal: bool) {
    let mut rows = vec![];
    let mut old = vec![];
    let mut omitted = 0;
    for s in 0..n {
        let count = ((misses + s % 2) / 2).min(k - 1);
        omitted += count;
        let mut row = vec![];
        let mut then = vec![];
        for a in 0..k {
            let mut law = vec![];
            let mut prior = vec![];
            for e in 0..f {
                let next = if local {
                    (s % (n - f + 1)) + e
                } else {
                    (n - 1) * e / (f - 1)
                };
                let reward = if a < k - count { 1. } else { -4. }
                    + if unequal {
                        (2 * e + 1) as f64 - f as f64
                    } else {
                        0.
                    };
                let p = if f == 2 || e == 1 { 0.5 } else { 0.25 };
                law.push(Branch::new(p, next, reward));
                prior.push(prior::rl::mdp::Branch::new(p, next, reward));
            }
            row.push(law);
            then.push(prior);
        }
        rows.push(row);
        old.push(then);
    }
    let model = Mdp::new(0, rows).unwrap();
    let reference = prior::rl::mdp::Mdp::new(0, old).unwrap();
    let call = |i: u8| {
        let now = Instant::now();
        if i == b'd' {
            let result = black_box(reference.value_iteration(1., 0., 96).unwrap());
            assert_eq!(result.values[0], 96.);
        } else {
            let run = if i == b'c' {
                Mdp::screened_value_iteration
            } else {
                Mdp::dense_value_iteration
            };
            let result = black_box(run(&model, 1., 0., 96).unwrap());
            assert_eq!(result.values[0], 96.);
        }
        now.elapsed().as_nanos()
    };
    for &i in b"acde" {
        call(i);
    }
    for group in ["acde", "cdea", "deac"] {
        print!("{k} {f} {local} {unequal} {omitted} {group}");
        for i in group.bytes().chain(group.bytes().rev()) {
            print!(" {}", call(i));
        }
        println!();
    }
}

fn main() {
    for k in [4, 6, 8, 16] {
        for f in [2, 3] {
            for m in [1, 2, 4, 8] {
                for local in [false, true] {
                    for unequal in [false, true] {
                        probe(128, k, f, m, local, unequal)
                    }
                }
            }
        }
    }
}
