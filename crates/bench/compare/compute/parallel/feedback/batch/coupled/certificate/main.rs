//! Check the repaired six-index inequality.
// usage: certificate [--coefficients LEFT RIGHT]
mod poly;
mod terms;

use poly::{Layers, enumerate};
use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};

// Fix a power of the smallest score. Prove the remaining homogeneous polynomial P nonnegative by multiplying by the sum of the five gaps.
// When all five vanish the conclusion also follows by continuity.
fn certify(mut terms: BTreeMap<[usize; 5], i128>) -> usize {
    for step in 0..=20 {
        if terms.values().all(|&x| x >= 0) {
            return step;
        }
        assert!(step < 20, "uncertified polynomial");
        let mut next = BTreeMap::new();
        for (powers, value) in terms {
            for j in 0..5 {
                let mut raised = powers;
                raised[j] += 1;
                *next.entry(raised).or_insert(0_i128) += value;
            }
        }
        terms = next;
    }
    unreachable!()
}

fn check(coeffs: &[i128]) -> (usize, usize) {
    assert_eq!(coeffs.len(), 575_757);
    let negative = coeffs.iter().filter(|&&v| v < 0).count();
    let mut slices: [_; 35] = std::array::from_fn(|_| BTreeMap::new());
    let mut index = 0;
    enumerate(34, |[low, a, b, c, d, e]| {
        let v = coeffs[index];
        if v != 0 {
            assert!(slices[low].insert([a, b, c, d, e], v).is_none());
        }
        index += 1;
    });
    assert_eq!(coeffs.len(), index);
    let maximum = slices.into_iter().map(certify).max().unwrap();
    (negative, maximum)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let keys: Vec<(usize, usize)> = match args.as_slice() {
        [] => (0..8)
            .flat_map(|a| (a..=(a + 1).min(7)).map(move |b| (a, b)))
            .collect(),
        [flag, a, b] if flag == "--coefficients" => {
            let left: usize = a.parse().unwrap();
            let right: usize = b.parse().unwrap();
            assert!(left <= right && right - left <= 1 && right <= 7);
            let layers = Layers::new();
            let mut out = io::BufWriter::new(io::stdout().lock());
            for c in layers.clear(terms::initial(&layers, left, right)) {
                out.write_all(&c.to_le_bytes()).unwrap();
            }
            out.flush().unwrap();
            return;
        }
        _ => panic!("usage: certificate [--coefficients LEFT RIGHT]"),
    };
    let layers = Layers::new();
    for (left, right) in keys {
        let coeffs = layers.clear(terms::initial(&layers, left, right));
        let (negative, maximum) = check(&coeffs);
        let total: i128 = coeffs.iter().sum();
        println!("{left} {right} {negative} {maximum} {total}");
    }
}
