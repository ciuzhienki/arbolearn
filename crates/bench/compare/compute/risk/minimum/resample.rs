//! Resample entire draw pairs within each blind panel.

use std::io::{self, Read};

struct Stream(u64);

impl Stream {
    fn index(&mut self, n: usize) -> usize {
        let span = n as u64;
        let rejected = span.wrapping_neg() % span;
        loop {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = self.0;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let product = u128::from(x ^ (x >> 31)) * u128::from(span);
            if product as u64 >= rejected {
                return (product >> 64) as usize;
            }
        }
    }
}

fn bottom(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (lower, boundary, _) = values.select_nth_unstable_by(n / 20, f64::total_cmp);
    (lower.iter().sum::<f64>() * 20. + *boundary * (n % 20) as f64) / n as f64
}

#[derive(Clone, Copy)]
struct Pair {
    delta: [f64; 5],
    left: f64,
    right: f64,
}

fn summarize(sample: impl Iterator<Item = Pair>, a: &mut [f64], b: &mut [f64]) -> [f64; 6] {
    let mut result = [0.; 6];
    for (i, pair) in sample.enumerate() {
        for (j, d) in pair.delta.iter().enumerate() {
            result[j] += d;
        }
        a[i] = pair.left;
        b[i] = pair.right;
    }
    for x in &mut result[..5] {
        *x /= a.len() as f64;
    }
    result[5] = bottom(a) - bottom(b);
    result
}

fn intervals(draws: &[Pair], repeats: usize, family: usize) {
    let mut stream = Stream(0x2c21_0c35);
    let mut stats: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(repeats));
    let mut a = vec![0.; draws.len()];
    let mut b = a.clone();
    let point = summarize(draws.iter().copied(), &mut a, &mut b);
    let half = draws.len() / 2;
    for _ in 0..repeats {
        let sample =
            (0..draws.len()).map(|i| draws[if i < half { 0 } else { half } + stream.index(half)]);
        let outcome = summarize(sample, &mut a, &mut b);
        for (col, x) in stats.iter_mut().zip(outcome) {
            col.push(x);
        }
    }
    for (i, col) in stats.iter_mut().enumerate() {
        col.sort_unstable_by(f64::total_cmp);
        let k = repeats / (20 * if i == 5 { 1 } else { family });
        println!("{} {} {}", point[i], col[k], col[repeats - k - 1]);
    }
}

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut fields = text.split_whitespace();
    let repeats: usize = fields.next().unwrap().parse().unwrap();
    let family: usize = fields.next().unwrap().parse().unwrap();
    let mut data = vec![];
    while let Some(first) = fields.next() {
        let left = first.parse::<f64>().unwrap();
        let mut number = || fields.next().unwrap().parse::<f64>().unwrap();
        let right = number();
        data.push(Pair {
            left,
            right,
            delta: std::array::from_fn(|_| number() - number()),
        });
    }
    assert!(data.len() >= 4 && data.len().is_multiple_of(2));
    assert!(family > 0 && repeats >= 40 * family);
    intervals(&data, repeats, family);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_boundary_and_zero_effect() {
        let mut scores: Vec<_> = (0..30).map(f64::from).rev().collect();
        assert_eq!(bottom(&mut scores), 1. / 3.);
        let pair = Pair {
            left: 7.,
            right: 7.,
            delta: [0.; 5],
        };
        assert_eq!(
            summarize([pair; 4].into_iter(), &mut [0.; 4], &mut [0.; 4]),
            [0.; 6]
        );
    }
}
