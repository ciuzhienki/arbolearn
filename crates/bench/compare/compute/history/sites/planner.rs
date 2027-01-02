//! Empirical planning from prefix counts only. The allocator never sees test outcomes.

use crate::dynamics::{
    Cell, Counts, Observations, Policy, SITES, Table, Tape, act, position, target,
};
use crate::task::draw;

fn contrast(site: &Table) -> Cell {
    let mut out = Cell::default();
    for group in site.as_chunks::<3>().0 {
        out.add(group[2], 1. / 12.);
        out.add(group[0], -1. / 12.);
    }
    out.p *= 1.5;
    out
}

fn weights(counts: &Counts, x: f64, width: f64) -> [f64; SITES] {
    let mut near = f64::INFINITY;
    let mut idx = 0;
    let mut result = std::array::from_fn(|j| {
        let distance = (x - position(j)).abs();
        if counts[j] > 0 && distance < near {
            idx = j;
            near = distance;
        }
        (1. - distance / width).max(0.) * counts[j] as f64
    });
    let total = result.iter().sum::<f64>();
    if total < 1e-12 {
        result.fill(0.);
        result[idx] = 1.;
    } else {
        for w in &mut result {
            *w /= total;
        }
    }
    result
}

fn average(data: &Observations, weights: &[f64; SITES]) -> Table {
    let mut result = Table::default();
    for (table, &w) in data.iter().zip(weights) {
        if w > 0. {
            for (cell, &item) in result.iter_mut().zip(table) {
                cell.add(item, w);
            }
        }
    }
    result
}

fn offset(base: &Table, delta: Cell) -> Table {
    std::array::from_fn(|i| {
        let mut item = base[i];
        item.add(delta, (i % 3) as f64 - 1.);
        item.p = if i >= 12 { 0. } else { item.p.clamp(0., 1.) };
        item
    })
}

struct Predictor {
    pooled: Table,
    slope: Cell,
    items: [Cell; SITES],
}

impl Predictor {
    fn new(counts: &Counts, data: &Observations) -> Self {
        let pooled = average(data, &weights(counts, 0., f64::INFINITY));
        let slope = contrast(&pooled);
        let items = std::array::from_fn(|i| contrast(&data[i]));
        Self {
            pooled,
            slope,
            items,
        }
    }

    fn change(&self, w: &[f64; SITES]) -> Cell {
        let mut result = self.slope.scaled(-1.);
        for (item, &fraction) in self.items.iter().zip(w) {
            result.add(*item, fraction);
        }
        result
    }
}

pub fn plan(counts: &Counts, data: &Observations, width: f64, shrink: f64) -> Policy {
    let model = Predictor::new(counts, data);
    std::array::from_fn(|i| {
        let w = weights(counts, target(i), width);
        if shrink < 0. {
            return act(&average(data, &w));
        }
        let delta = model.change(&w).scaled(shrink);
        act(&offset(&model.pooled, delta))
    })
}

pub const SMALL: [usize; 7] = [1, 4, 7, 10, 13, 16, 19];
pub const LARGE: [usize; 14] = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20];

fn permutation(seed: u64) -> [usize; SITES] {
    let mut rank: [usize; SITES] = std::array::from_fn(|i| i);
    rank.sort_by(|&a, &b| draw(seed, a).total_cmp(&draw(seed, b)));
    rank
}

pub fn spread(mut counts: Counts, sites: &[usize], sweeps: usize) -> Counts {
    for j in sites.iter().cycle().take(sweeps) {
        counts[*j] += 1;
    }
    counts
}

pub fn fixed(which: usize, seed: u64, budget: usize) -> Counts {
    let empty = [0; SITES];
    match which {
        0 => spread(empty, &SMALL, budget),
        1 => spread(empty, &LARGE, budget),
        2 => spread(empty, &permutation(seed), budget),
        3 => spread(
            spread(empty, &SMALL, budget / 2),
            &permutation(seed)[..7],
            budget / 2,
        ),
        _ => panic!("unknown design"),
    }
}

pub fn choose(scores: &[f64; SITES], seed: u64) -> usize {
    assert!(scores.iter().all(|v| v.is_finite()));
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut best = (-1., 0);
    for (j, &v) in scores.iter().enumerate() {
        if maximum - v <= 1e-10 && draw(seed, j) > best.0 {
            best = (draw(seed, j), j);
        }
    }
    best.1
}

fn priority(counts: &Counts, data: &Observations, seed: u64) -> usize {
    let model = Predictor::new(counts, data);
    let mut scores = [0.; SITES];
    for j in 0..SITES {
        let change = model.change(&weights(counts, position(j), 0.10));
        let n: f64 = counts
            .iter()
            .enumerate()
            .map(|(k, &v)| v as f64 * (1. - 0.4 * j.abs_diff(k) as f64).max(0.))
            .sum();
        let signal = (change.r + 0.2 * change.p).abs();
        scores[j] = (1. + 30. * signal) / (n + counts[j] as f64 + 1.);
    }
    choose(&scores, seed)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Schedule {
    pub counts: Counts,
    pub picks: [u8; 7],
}

pub fn allocate(
    tape: &Tape,
    seed: u64,
    budget: usize,
    design: usize,
    peak: Option<f64>,
) -> Schedule {
    assert!([140, 280].contains(&budget));
    assert_eq!(peak.is_some(), design == 24);
    let mut picks = [255; 7];
    let counts = if let Some(x) = peak {
        let mut counts = fixed(2, seed, budget / 2);
        counts[(x * SITES as f64) as usize] += budget / 2;
        counts
    } else if design < 4 {
        fixed(design, seed, budget)
    } else {
        assert!(design < 24);
        let group = if design < 8 {
            design - 4
        } else {
            (design - 8) / 4
        };
        let grid = if group < 2 { 0 } else { 2 };
        let base = budget / 4 * (2 + group % 2);
        let batch = (budget - base) / 7;
        let mut current = fixed(grid, seed, base);
        for pick in &mut picks {
            let site = if design < 8 {
                let empty = [Table::default(); SITES];
                information(&current, &empty, seed, batch, 0)
            } else {
                let data = tape.observe(&current);
                let mode = (design - 8) % 4;
                if mode == 0 {
                    priority(&current, &data, seed)
                } else {
                    information(&current, &data, seed, batch, mode)
                }
            };
            current[site] += batch;
            *pick = site as u8;
        }
        current
    };
    assert_eq!(counts.iter().sum::<usize>(), budget);
    assert!(counts.iter().all(|&n| n <= 160));
    Schedule { counts, picks }
}

pub fn policy(smooth: usize, counts: &Counts, data: &Observations) -> Policy {
    match smooth {
        0 => plan(counts, data, 1., 0.),
        1 => plan(counts, data, 0.18, -1.),
        2 => plan(counts, data, 0.12, 1.),
        3 => plan(counts, data, 0.18, 1.),
        4 => kriging(counts, data, 0.075, 16.),
        5 => kriging(counts, data, 0.12, 6.),
        _ => panic!("unknown planner"),
    }
}

// The fitted covariance is a planning proxy. Its diagonal is not a calibrated error bar.
const TOTAL: usize = SITES + crate::dynamics::TEST;

fn working_x(index: usize) -> f64 {
    if index < SITES {
        position(index)
    } else {
        target(index - SITES)
    }
}

struct Field {
    changes: [Cell; TOTAL],
    covariance: [[f64; SITES]; TOTAL],
}

impl Field {
    fn fit(model: &Predictor, counts: &Counts, length: f64, noise: f64, rows: usize) -> Self {
        let mut changes = [Cell::default(); TOTAL];
        let mut covariance = [[0.; SITES]; TOTAL];
        for (j, row) in covariance.iter_mut().enumerate().take(rows) {
            let x = working_x(j);
            for (k, item) in row.iter_mut().enumerate() {
                let y = position(k);
                *item =
                    16. + 12. * (x - 0.5) * (y - 0.5) + (-0.5 * ((x - y) / length).powi(2)).exp();
            }
        }
        for (j, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut residual = model.items[j];
            residual.add(model.slope, -1.);
            residual.add(changes[j], -1.);
            let row = covariance[j];
            let denom = row[j] + noise / count as f64;
            assert!(denom > 0.);
            for (w, delta) in covariance.iter_mut().zip(&mut changes).take(rows) {
                let ratio = w[j] / denom;
                delta.add(residual, ratio);
                for (entry, v) in w.iter_mut().zip(row) {
                    *entry -= ratio * v;
                }
            }
        }
        Self {
            changes,
            covariance,
        }
    }
}

pub fn kriging(counts: &Counts, data: &Observations, length: f64, noise: f64) -> Policy {
    let model = Predictor::new(counts, data);
    let field = Field::fit(&model, counts, length, noise, TOTAL);
    std::array::from_fn(|i| act(&offset(&model.pooled, field.changes[SITES + i])))
}

fn ambiguity(table: &Table, spread: f64) -> f64 {
    let mut values = [0.; 8];
    let mut score = 0.;
    for i in (0..6).rev() {
        let k = i / 2 * 2 + 2;
        let qs =
            std::array::from_fn::<_, 3, _>(|a| table[3 * i + a].value([values[k], values[k + 1]]));
        let mut best = 0;
        for a in 1..3 {
            if qs[a] > qs[best] {
                best = a;
            }
        }
        values[i] = qs[best];
        for (a, q) in qs.iter().enumerate() {
            if a == best {
                continue;
            }
            let steps = a.abs_diff(best) as f64;
            let z = (qs[best] - q) / (steps * spread);
            score += steps * (-0.5 * z * z).exp();
        }
    }
    score
}

fn information(
    counts: &Counts,
    data: &Observations,
    seed: u64,
    batch: usize,
    mode: usize,
) -> usize {
    let model = Predictor::new(counts, data);
    let field = Field::fit(&model, counts, 0.075, 16., SITES);
    let variance = &field.covariance;
    let mut scores = [0.; SITES];
    for (j, row) in variance.iter().enumerate().take(SITES) {
        let sigma = row[j].sqrt();
        let factor = match mode {
            0 => 1.,
            1 | 2 => {
                let scale = if mode == 1 { 0.03 } else { 0.012 };
                let table = offset(&model.pooled, field.changes[j]);
                (0.1 + ambiguity(&table, scale * sigma)) / sigma
            }
            3 => (1. + (field.changes[j].r + 0.2 * field.changes[j].p).abs() * 50.) / sigma,
            _ => panic!("unknown mode"),
        };
        for (k, score) in scores.iter_mut().enumerate() {
            *score += factor * row[k].powi(2) / (variance[k][k] + 16. / batch as f64);
        }
    }
    choose(&scores, seed)
}
