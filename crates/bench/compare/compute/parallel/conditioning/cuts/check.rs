//! Stream synthetic packets from the Python comparison.
mod kernel;

use kernel::{Method::*, estimate};
use std::io;

fn main() {
    for line in io::stdin().lines() {
        let line = line.unwrap();
        let mut words = line.split_whitespace();
        let mut next = || words.next().unwrap();
        let d = next().parse::<usize>().unwrap();
        let total = next().parse().unwrap();
        let low = next().parse().unwrap();
        let high = next().parse().unwrap();
        let p: Vec<_> = (0..d).map(|_| next().parse().unwrap()).collect();
        let m: Vec<_> = (0..d).map(|_| next().parse().unwrap()).collect();
        let q: Vec<_> = (0..d).map(|_| next().parse().unwrap()).collect();
        let rows: Vec<_> = (0..4)
            .map(|_| {
                (0..next().parse::<usize>().unwrap())
                    .map(|_| next().parse().unwrap())
                    .collect()
            })
            .collect();
        assert!(words.next().is_none());
        let [a, b, c] = [Anchor, Paired, Cyclic]
            .map(|method| estimate(method, total, &p, low, high, &m, &q, &rows));
        println!("{a} {b} {c}");
    }
}

#[test]
fn adjacent_repeats() {
    let rows = [vec![1, 1], vec![0], vec![0], vec![0, 0]];
    for (method, exact) in [(Anchor, 3. / 4.), (Paired, 17. / 24.), (Cyclic, 25. / 36.)] {
        let got = estimate(method, 2, &[1, 1], 1, 2, &[1, 2], &[0., 1.], &rows);
        assert!((got - exact).abs() < 1e-15);
    }
}

#[test]
fn all_mask_words_contribute() {
    for d in [64, 65, 129] {
        let rows = vec![(0..d).collect(); 4];
        let mut score = vec![0.; d];
        score[d - 1] = 1.;
        for method in [Anchor, Paired, Cyclic] {
            let got = estimate(
                method,
                d as u64,
                &vec![1; d],
                1,
                4,
                &vec![2; d],
                &score,
                &rows,
            );
            assert!((got - 1. / d as f64).abs() < 1e-13);
        }
    }
}

#[test]
fn periodic_word_crosses_the_cache_boundary() {
    let prior = [8, 4, 2, 1];
    let score = [1., -1., -1., -1.];
    let small: Vec<_> = (0..4).map(|i| vec![i]).collect();
    let value = |rows: &[Vec<usize>]| estimate(Cyclic, 15, &prior, 1, 4, &[3; 4], &score, rows);
    let rows = vec![[0, 1, 2, 3].repeat(144); 4];
    // Only pilots of length three are missing a label.
    let n = 2304.;
    let fraction = 6. / ((n - 1.) * (n - 2.) * (n - 3.));
    let exact = fraction * value(&small) + (1. - fraction) / 15.;
    assert!((value(&rows) - exact).abs() < 1e-14);
}
