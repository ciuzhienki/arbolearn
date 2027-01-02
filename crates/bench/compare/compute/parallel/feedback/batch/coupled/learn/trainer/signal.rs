//! Scores are indexed only in the chosen student and teacher slice.
use super::{Method, Method::*, bounds};
use crate::{edge, round};
use arbolearn::{rng::Rng, root::Posterior};

pub fn normalize(mut v: Vec<f64>) -> Vec<f64> {
    let total = v.iter().sum::<f64>();
    assert!(total.is_finite() && total > 0.);
    for w in &mut v {
        *w /= total;
    }
    v
}

pub fn distribution(scores: &[u64], mass: &[f64]) -> Vec<f64> {
    normalize(
        scores
            .iter()
            .zip(mass)
            .map(|(&s, &w)| w * s as f64)
            .collect(),
    )
}

pub fn adjusted(counts: &[u64], total: u64, beta: usize, k: usize) -> Vec<f64> {
    let (lo, hi) = bounds(beta);
    counts
        .iter()
        .map(|&c| {
            if k == 0 {
                return c as f64;
            }
            let single = (u128::from(c) * u128::from(hi)) as f64
                / (u128::from(total) * u128::from(lo) + u128::from(c) * u128::from(hi - lo)) as f64;
            let mut hit = 0.;
            for _ in 0..k {
                hit = single + (1. - single) * hit;
            }
            c as f64 / hit
        })
        .collect()
}

fn estimate(m: &[u64], x: &[u64], mass: &[f64], regress: bool) -> Vec<f64> {
    let mut target = distribution(x, mass);
    if regress {
        let y: Vec<_> = m
            .iter()
            .zip(x)
            .map(|(&a, &b)| (a as f64 / b as f64).ln())
            .collect();
        let center = target.iter().zip(&y).map(|(w, v)| w * v).sum::<f64>();
        for (v, d) in target.iter_mut().zip(y) {
            *v *= d - center;
        }
    } else {
        for (v, w) in target.iter_mut().zip(distribution(m, mass)) {
            *v = w - *v;
        }
    }
    target
}

fn crossed(pairs: &[[usize; 2]], m: &[u64], x: &[u64]) -> Vec<f64> {
    let mut out = vec![0.; m.len()];
    let k = pairs.len();
    let count = (k * (k - 1)) as f64;
    for (a, &[i, _]) in pairs.iter().enumerate() {
        for (b, &[_, j]) in pairs.iter().enumerate() {
            if a == b || i == j {
                continue;
            }
            let left = u128::from(m[i]) * u128::from(x[j]);
            let right = u128::from(x[i]) * u128::from(m[j]);
            let contrast = left.abs_diff(right) as f64 / (left as f64 + right as f64);
            let value = if left > right { contrast } else { -contrast } / count;
            out[i] += value;
            out[j] -= value;
        }
    }
    out
}

fn stratify(values: &mut [f64], draws: usize, rng: &mut Rng) {
    let mut result = vec![0.; values.len()];
    let masses = [1., -1.].map(|s| values.iter().map(|&v| (s * v).max(0.)).sum::<f64>());
    if masses.contains(&0.) {
        return;
    }
    for j in 0..draws {
        let q = (j as f64 + rng.open01()) / draws as f64;
        for (mass, sign) in masses.into_iter().zip([1., -1.]) {
            let mut r = q * mass;
            let mut last = None;
            for (i, &g) in values.iter().enumerate() {
                if sign * g > 0. {
                    last = Some(i);
                    r -= sign * g;
                    if r < 0. {
                        break;
                    }
                }
            }
            result[last.unwrap()] += sign * mass / draws as f64;
        }
    }
    values.copy_from_slice(&result);
}

pub struct Scores<'a> {
    pub request: Option<&'a Posterior>,
    pub m: &'a [u64],
    pub x: &'a [u64],
    pub counts: &'a [u64],
    pub total: u64,
    pub beta: usize,
    pub k: usize,
}

impl Scores<'_> {
    pub fn gradient(&self, method: Method, seeds: [u64; 3]) -> (Vec<f64>, bool) {
        let Self {
            request,
            m,
            x,
            counts,
            total,
            beta,
            k,
        } = *self;
        let mut g = match method {
            Mean | Mean4 | Mean3 | Plain4 | Context4 => request.unwrap().gradient(m, x).unwrap(),
            Ordered => request.unwrap().linear(m, x).unwrap(),
            Match | Cross4 | Cross3 | Direct4 => {
                let mut rng = Rng::new(seeds[0]);
                let pairs = request.unwrap().coupled(m, x, &mut rng).unwrap();
                if method == Match {
                    let mut out = vec![0.; m.len()];
                    edge::updates(&pairs, m, x, &mut rng, |e| {
                        out[e.plus] += e.mass;
                        out[e.minus] -= e.mass;
                    });
                    out
                } else if method == Direct4 {
                    let mut out = vec![0.; m.len()];
                    for [i, j] in pairs {
                        out[i] += 1. / k as f64;
                        out[j] -= 1. / k as f64;
                    }
                    out
                } else {
                    crossed(&pairs, m, x)
                }
            }
            Log | Log4 | Hajek | Hajek4 | Jack4 | Subset | Top | Top4 | Dense | Dense4
            | Stratified | Quota => {
                let corrected = matches!(method, Log | Log4 | Hajek | Hajek4 | Jack4);
                let mass = adjusted(counts, total, beta, if corrected { k } else { 0 });
                let mut out = estimate(m, x, &mass, matches!(method, Log | Log4));
                if method == Jack4 {
                    let prior = adjusted(counts, total, beta, k - 1);
                    let excluded = request.unwrap().exclusive(&mut Rng::new(seeds[1]));
                    assert_eq!(excluded.len(), k);
                    for y in &mut out {
                        *y *= k as f64;
                    }
                    for rows in excluded {
                        let mut kept = prior.clone();
                        for j in rows {
                            kept[j] = 0.;
                        }
                        for (y, v) in out.iter_mut().zip(estimate(m, x, &kept, false)) {
                            *y -= v * ((k - 1) as f64 / k as f64);
                        }
                    }
                }
                out
            }
            _ => unreachable!(),
        };
        let mut rng = Rng::new(seeds[2]);
        let big = match method {
            Mean4 | Plain4 | Context4 | Cross4 | Direct4 | Log4 | Hajek4 | Jack4 | Top4
            | Dense4 => round::thin(&mut g, k / 2, true, &mut rng).unwrap(),
            Mean3 | Cross3 => round::thin(&mut g, k / 2 + 1, false, &mut rng).unwrap(),
            Stratified => {
                stratify(&mut g, k / 2, &mut rng);
                false
            }
            _ => false,
        };
        assert!(g.iter().all(|v| v.is_finite()));
        (g, big)
    }
}
