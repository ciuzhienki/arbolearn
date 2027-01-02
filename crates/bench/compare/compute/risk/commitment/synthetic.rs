//! A skill valued by its own primitive steps cannot improve on a free continuation.

use crate::{Model, counts, estimate, merge};

pub fn check(setup: &Model, primitives: &Model, chosen: &str) {
    let model = merge(&[setup.clone(), primitives.clone()], &[1]);
    let mut free = [0.; 19];
    free[18] = 64.;
    let mut forced = free;
    for horizon in 1..=64 {
        let (mut next, mut repeat) = (free, forced);
        for (s, menu) in model.chunks(5).enumerate() {
            assert!(menu[3].is_empty() && menu[4].is_empty());
            let mut q = [0.; 3];
            for (a, bins) in menu[..3].iter().enumerate() {
                let (n, hits) = counts(bins);
                assert!(n >= 8);
                let immediate = -1. - 99. * estimate(n, hits);
                q[a] = immediate;
                if a == 1 {
                    repeat[s] = immediate;
                }
                for &(event, count) in bins {
                    let p = count as f64 / n as f64;
                    assert_eq!(event.length, 1);
                    q[a] += p * free[event.to];
                    if a == 1 {
                        let release = event.fall || event.to == 18;
                        repeat[s] += p * if release {
                            free[event.to]
                        } else {
                            forced[event.to]
                        };
                    }
                }
            }
            next[s] = q.into_iter().fold(f64::NEG_INFINITY, f64::max);
            assert!(repeat[s] <= q[1] + 1e-9);
            if horizon == 64 {
                let a = (chosen.as_bytes()[s] - b'0') as usize;
                assert!(a < 3 && next[s] - q[a] <= 1e-9 && repeat[s] <= q[a] + 1e-9);
            }
        }
        (free, forced) = (next, repeat);
    }
}
