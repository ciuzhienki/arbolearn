//! Two estimators sharing the sampled student and teacher pairs.
use crate::engine::contrast;

fn shares([i, j]: [usize; 2], m: &[u64], x: &[u64]) -> [f64; 2] {
    if i == j {
        return [0.5, 0.5];
    }
    let first = |a: usize, b: usize| {
        let w = u128::from(m[a].saturating_sub(x[a])) * u128::from(x[b]);
        let z = u128::from(x[b].saturating_sub(m[b])) * u128::from(m[a]);
        w as f64 + z as f64
    };
    let a = first(i, j);
    let b = first(j, i);
    assert!(a + b > 0.);
    [a / (a + b), b / (a + b)]
}

pub fn crossed(pairs: &[[usize; 2]], m: &[u64], x: &[u64], integrate: bool) -> Vec<f64> {
    let scale = 1. / (pairs.len() * (pairs.len() - 1)) as f64;
    let mut g = vec![0.; m.len()];
    let mut edge = |i: usize, j: usize, w: f64| {
        if i != j && w > 0. {
            let step = scale * w * contrast(m[i], x[i], m[j], x[j]);
            g[i] += step;
            g[j] -= step;
        }
    };
    let assignment: Vec<_> = if integrate {
        pairs.iter().map(|&z| shares(z, m, x)).collect()
    } else {
        vec![]
    };
    for (a, &left) in pairs.iter().enumerate() {
        for (b, &right) in pairs[..a].iter().enumerate() {
            if integrate {
                let p = assignment[a];
                let q = assignment[b];
                for s in 0..2 {
                    for t in 0..2 {
                        let w = p[s] * q[1 - t] + p[1 - s] * q[t];
                        edge(left[s], right[t], w);
                    }
                }
            } else {
                edge(left[0], right[1], 1.);
                edge(right[0], left[1], 1.);
            }
        }
    }
    g
}
