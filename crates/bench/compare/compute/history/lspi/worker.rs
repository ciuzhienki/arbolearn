//! Standalone readouts. Standard input carries only anchors and observed draws.
use std::io::{self, Read};
use std::time::Instant;

const STATES: usize = 30;
const ACTIONS: usize = 3;
const WIDTH: usize = 6;
const DIM: usize = WIDTH * ACTIONS;
const GAMMA: f64 = 0.95;
const TIE: f64 = 1e-10;
const LIMIT: usize = 8;
const METHODS: [&str; 5] = ["Local", "Quadratic", "Pooled", "FQI", "LSPI"];

type Matrix<const N: usize> = [[f64; N]; N];
type Counts = [[[i32; 3]; ACTIONS]; STATES];
type Features = [[f64; WIDTH]; STATES];
type Values = [[f64; ACTIONS]; STATES];
type Policy = [usize; STATES];

fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |a, b| a.max(b.abs()))
}
fn inf<const N: usize>(a: &Matrix<N>) -> f64 {
    a.iter()
        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

struct Lu<const N: usize> {
    a: Matrix<N>,
    packed: Matrix<N>,
    order: [usize; N],
    scale: f64,
    condition: f64,
}
impl<const N: usize> Lu<N> {
    fn new(a: Matrix<N>) -> Result<Self, &'static str> {
        let scale = inf(&a);
        if !scale.is_finite() || a.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite");
        }
        let mut lu = Self {
            a,
            packed: a,
            order: std::array::from_fn(|i| i),
            scale,
            condition: 0.0,
        };
        let m = &mut lu.packed;
        for k in 0..N {
            let mut p = k;
            for i in k + 1..N {
                if m[i][k].abs() > m[p][k].abs() {
                    p = i;
                }
            }
            if m[p][k].abs() <= scale * 1e-12 {
                return Err("pivot");
            }
            m.swap(k, p);
            lu.order.swap(k, p);
            let pivot = m[k];
            for row in &mut m[k + 1..] {
                row[k] /= pivot[k];
                for j in k + 1..N {
                    row[j] -= row[k] * pivot[j];
                }
            }
        }
        let mut sums = [0.0; N];
        for j in 0..N {
            let mut unit = [0.0; N];
            unit[j] = 1.0;
            let col = lu.apply(unit)?;
            for i in 0..N {
                sums[i] += col[i].abs();
            }
        }
        lu.condition = norm(&sums) * scale;
        if !lu.condition.is_finite() || lu.condition > 1e10 {
            return Err("condition");
        }
        Ok(lu)
    }
    fn apply(&self, b: [f64; N]) -> Result<[f64; N], &'static str> {
        let mut w = self.order.map(|i| b[i]);
        for (i, row) in self.packed.iter().enumerate() {
            for j in 0..i {
                w[i] -= row[j] * w[j];
            }
        }
        for (i, row) in self.packed.iter().enumerate().rev() {
            for j in i + 1..N {
                w[i] -= row[j] * w[j];
            }
            w[i] /= row[i];
        }
        if w.iter().all(|v| v.is_finite()) {
            Ok(w)
        } else {
            Err("nonfinite")
        }
    }
    fn solve(&self, b: [f64; N]) -> Result<([f64; N], f64), &'static str> {
        let w = self.apply(b)?;
        let err = std::array::from_fn::<_, N, _>(|i| dot(&self.a[i], &w) - b[i]);
        let scale = self.scale * norm(&w) + norm(&b);
        if !scale.is_finite() || err.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite");
        }
        let residual = if scale == 0.0 {
            0.0
        } else {
            norm(&err) / scale
        };
        if residual > 1e-11 {
            return Err("residual");
        }
        Ok((w, residual))
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn peak(q: [f64; 3]) -> f64 {
    q[0].max(q[1]).max(q[2])
}
fn greedy(q: &Values) -> Policy {
    q.map(|row| row.iter().position(|x| peak(row) - x <= TIE).unwrap())
}

struct Stats {
    z: Features,
    shifted: Matrix<DIM>,
    h: [[f64; DIM]; STATES],
    b: [f64; DIM],
}
impl Stats {
    fn build(x: &[f64; 5], counts: &Counts) -> Self {
        let mut model = Self {
            z: [[0.0; WIDTH]; STATES],
            shifted: [[0.0; DIM]; DIM],
            h: [[0.0; DIM]; STATES],
            b: [0.0; DIM],
        };
        for (i, row) in model.shifted.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for (i, actions) in counts.iter().enumerate() {
            let u = x[i / 6];
            let t = i % 6 / 2;
            let s = if i.is_multiple_of(2) { -1.0 } else { 1.0 };
            let v = t as f64 - 1.0;
            let z = [1.0, u, s, v, u * s, u * v];
            model.z[i] = z;
            for (a, &[n, pay, ones]) in actions.iter().enumerate() {
                if n == 0 {
                    continue;
                }
                for (j, &y) in z.iter().enumerate() {
                    let row = a * WIDTH + j;
                    model.b[row] += y * f64::from(pay) / 100.0;
                    for (k, &r) in z.iter().enumerate() {
                        model.shifted[row][a * WIDTH + k] += y * r * f64::from(n);
                    }
                    if t < 2 {
                        let j = i - i % 2 + 2;
                        model.h[j][row] += GAMMA * y * f64::from(n - ones);
                        model.h[j + 1][row] += GAMMA * y * f64::from(ones);
                    }
                }
            }
        }
        model
    }
    fn predict(&self, w: &[f64; DIM]) -> Values {
        self.z
            .map(|z| std::array::from_fn(|a| dot(&z, &w[a * WIDTH..(a + 1) * WIDTH])))
    }
    fn evaluate(&self, policy: &Policy) -> Matrix<DIM> {
        let mut a = self.shifted;
        for (j, &action) in policy.iter().enumerate() {
            for (row, &h) in a.iter_mut().zip(&self.h[j]) {
                if h == 0.0 {
                    continue;
                }
                for (k, z) in self.z[j].iter().enumerate() {
                    row[action * WIDTH + k] -= h * z;
                }
            }
        }
        a
    }
}

#[derive(Default)]
struct Fit {
    status: &'static str,
    q: Values,
    policy: Policy,
    weights: Vec<[f64; DIM]>,
    checks: Vec<[f64; 2]>,
    moves: Vec<Policy>,
}
impl Fit {
    fn record(&mut self, stats: &Stats, lu: &Lu<DIM>, rhs: [f64; DIM]) -> Result<(), &'static str> {
        let (w, error) = lu.solve(rhs)?;
        let q = stats.predict(&w);
        if q.iter().flatten().any(|x| !x.is_finite()) {
            return Err("nonfinite");
        }
        self.q = q;
        self.policy = greedy(&q);
        self.moves.push(self.policy);
        self.weights.push(w);
        self.checks.push([lu.condition, error]);
        Ok(())
    }
    fn train(&mut self, stats: &Stats, lspi: bool) -> Result<(), &'static str> {
        if lspi {
            let mut policy = [0; STATES];
            for _ in 0..LIMIT {
                let lu = Lu::new(stats.evaluate(&policy))?;
                self.record(stats, &lu, stats.b)?;
                if policy == self.policy {
                    return Ok(());
                }
                if self.policy == [0; STATES]
                    || self.moves[..self.moves.len() - 1].contains(&self.policy)
                {
                    return Err("cycle");
                }
                policy = self.policy;
            }
            return Err("limit");
        }
        let lu = Lu::new(stats.shifted)?;
        for _ in 0..LIMIT {
            let mut rhs = stats.b;
            for (row, h) in self.q.iter().zip(&stats.h) {
                let v = peak(*row);
                for (out, y) in rhs.iter_mut().zip(h) {
                    *out += v * y;
                }
            }
            self.record(stats, &lu, rhs)?;
        }
        Ok(())
    }
}

fn empirical(counts: &Counts, x: &[f64; 5], pooled: bool) -> Values {
    let mut q = [[0.0; 3]; STATES];
    for h in (0..6).rev() {
        for a in 0..3 {
            let rows = std::array::from_fn::<_, 5, _>(|k| counts[6 * k + h][a]);
            let average = |[n, r, y]: [i32; 3]| {
                assert!(n > 0);
                [
                    f64::from(r) / (100.0 * f64::from(n)),
                    f64::from(y) / f64::from(n),
                ]
            };
            let pool = if pooled {
                Some(average(std::array::from_fn(|j| {
                    rows.iter().map(|cell| cell[j]).sum()
                })))
            } else {
                None
            };
            for k in 0..5 {
                let i = k * 6 + h;
                let [r, p] = if let Some(avg) = pool {
                    avg
                } else if rows[k][0] != 0 {
                    average(rows[k])
                } else {
                    let left = (0..k).rev().find(|&j| rows[j][0] != 0);
                    let right = (k + 1..5).find(|&j| rows[j][0] != 0);
                    match (left, right) {
                        (Some(l), Some(u)) => {
                            let lower = average(rows[l]);
                            let upper = average(rows[u]);
                            let f = (x[k] - x[l]) / (x[u] - x[l]);
                            std::array::from_fn(|j| lower[j] + f * (upper[j] - lower[j]))
                        }
                        (Some(j), None) | (None, Some(j)) => average(rows[j]),
                        _ => panic!("missing stratum"),
                    }
                };
                q[i][a] = r + if h >= 4 {
                    0.0
                } else {
                    let j = i - i % 2 + 2;
                    GAMMA * ((1.0 - p) * peak(q[j]) + p * peak(q[j + 1]))
                };
            }
        }
    }
    q
}

fn quadratic(x: &[f64; 5], q: &Values) -> Values {
    // Changing the coordinate to 2x - 1 preserves the polynomial space.
    let basis = x.map(|v| [1.0, v, v * v]);
    let gram: Matrix<3> =
        std::array::from_fn(|i| std::array::from_fn(|j| basis.iter().map(|z| z[i] * z[j]).sum()));
    let lu = Lu::new(gram).unwrap();
    let mut out = [[0.0; 3]; STATES];
    for h in 0..6 {
        for a in 0..3 {
            let rhs = std::array::from_fn(|j| {
                basis
                    .iter()
                    .enumerate()
                    .map(|(k, z)| z[j] * q[6 * k + h][a])
                    .sum()
            });
            let (w, _) = lu.solve(rhs).unwrap();
            for (k, z) in basis.iter().enumerate() {
                out[6 * k + h][a] = dot(z, &w);
            }
        }
    }
    out
}

fn readout(id: usize, x: &[f64; 5], counts: &Counts, stats: &Stats) -> Fit {
    let mut fit = Fit {
        status: "ok",
        ..Fit::default()
    };
    if id < 3 {
        fit.q = empirical(counts, x, id == 2);
        if id == 1 {
            fit.q = quadratic(x, &fit.q);
        }
        fit.policy = greedy(&fit.q);
    } else if let Err(reason) = fit.train(stats, id == 4) {
        fit.status = reason;
    }
    fit
}
fn capture(x: &[f64; 5], counts: &Counts, seq: usize, sweep: usize, elapsed: u128) {
    let start = Instant::now();
    let stats = Stats::build(x, counts);
    let setup = start.elapsed().as_nanos();
    let mut fits: [(Fit, u128); 5] = Default::default();
    for j in 0..5 {
        let id = (seq + j) % 5;
        let start = Instant::now();
        let fit = readout(id, x, counts, &stats);
        fits[id] = (fit, start.elapsed().as_nanos());
    }
    print!(
        "{{\"index\":{seq},\"sweeps\":{sweep},\"count_ns\":{elapsed},\"linear_ns\":{setup},\"counts\":{counts:?},\"fits\":{{"
    );
    for (id, (fit, ns)) in fits.iter().enumerate() {
        let sep = if id == 0 { "" } else { "," };
        print!(
            "{sep}\"{}\":{{\"status\":\"{}\",\"ns\":{ns},\"q\":{:?},\"policy\":{:?},\"moves\":{:?},\"weights\":{:?},\"checks\":{:?}}}",
            METHODS[id], fit.status, fit.q, fit.policy, fit.moves, fit.weights, fit.checks
        );
    }
    println!("}}}}");
}

fn observe(rows: &mut Counts, sweep: &[u8]) {
    for (i, draw) in sweep.as_chunks::<3>().0.iter().enumerate() {
        let cell = &mut rows[i][usize::from(draw[0])];
        cell[0] += 1;
        cell[1] += i32::from(draw[1] as i8);
        let next = usize::from(draw[2]);
        if i % 6 < 4 {
            assert_eq!(next / 2, i / 2 + 1);
            cell[2] += (next % 2) as i32;
        } else {
            assert_eq!(next, 255);
        }
    }
}

fn main() {
    let mut tape = Vec::new();
    io::stdin().read_to_end(&mut tape).unwrap();
    let mut tape = &tape[..];
    let mut seq = 0;
    while !tape.is_empty() {
        let anchors: [u8; 5] = tape[..5].try_into().unwrap();
        assert!(matches!(anchors, [0, 1, 2, 6, 8] | [0, 2, 6, 7, 8]));
        let x = anchors.map(|j| f64::from(j) / 4.0 - 1.0);
        tape = &tape[5..];
        let mut counts = [[[0; 3]; ACTIONS]; STATES];
        let mut sweeps = 0;
        for expected in [1, 2] {
            let start = Instant::now();
            loop {
                let (batch, tail) = tape.split_at(3 * STATES + 1);
                tape = tail;
                observe(&mut counts, &batch[..3 * STATES]);
                sweeps += 1;
                if batch[3 * STATES] != 0 {
                    assert_eq!(batch[3 * STATES], expected);
                    break;
                }
            }
            capture(&x, &counts, seq, sweeps, start.elapsed().as_nanos());
            seq += 1;
        }
    }
    assert!(seq > 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve_and_reject() {
        let lu = Lu::new([[0.0, 1.0], [2.0, 1.0]]).unwrap();
        let (w, e) = lu.solve([2.0, 8.0]).unwrap();
        assert_eq!(w, [3.0, 2.0]);
        assert_eq!(e, 0.0);
        assert_eq!(lu.condition, 3.0);
        assert_eq!(lu.solve([0.0, 0.0]).unwrap().1, 0.0);
        assert!(matches!(Lu::new([[1.0, 2.0], [2.0, 4.0]]), Err("pivot")));
        assert!(matches!(Lu::new([[1.0, 0.0], [0.0, 1e-12]]), Err("pivot")));
        assert!(matches!(
            Lu::new([[1.0, 0.0], [0.0, 1e-11]]),
            Err("condition")
        ));
        assert!(matches!(Lu::new([[f64::NAN]]), Err("nonfinite")));
        assert!(matches!(lu.solve([0.0, f64::INFINITY]), Err("nonfinite")));
    }
    #[test]
    fn grouped_matches_explicit_projection() {
        let mut counts = [[[0; 3]; 3]; STATES];
        counts[0][1] = [1, -9, 1];
        counts[5][0] = [1, 47, 0];
        let stats = Stats::build(&[-1.0, -0.75, -0.5, 0.5, 1.0], &counts);
        let policy = [2; STATES];
        let a = stats.evaluate(&policy);
        let phi = |i: usize, act: usize| {
            std::array::from_fn::<_, DIM, _>(|j| {
                if j / WIDTH == act {
                    stats.z[i][j % WIDTH]
                } else {
                    0.0
                }
            })
        };
        let f = phi(0, 1);
        let g = phi(3, 2);
        let terminal = phi(5, 0);
        for (i, row) in a.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let pred =
                    f64::from(i == j) + f[i] * (f[j] - GAMMA * g[j]) + terminal[i] * terminal[j];
                assert!((v - pred).abs() < 1e-14);
            }
            assert!((stats.b[i] - (-0.09 * f[i] + 0.47 * terminal[i])).abs() < 1e-14);
        }
    }
    #[test]
    fn interpolation_hold_and_ties() {
        let mut counts = [[[0; 3]; 3]; STATES];
        for h in 0..6 {
            counts[6 + h] = [[1, -40, 0]; 3];
            counts[18 + h] = [[3, 180, 0]; 3];
        }
        let x = [-1.0, -0.75, -0.5, 0.5, 1.0];
        let local = empirical(&counts, &x, false);
        let pooled = empirical(&counts, &x, true);
        for (k, target) in [-0.4, -0.4, -0.2, 0.6, 0.6].iter().enumerate() {
            assert!((local[6 * k + 5][0] - target).abs() < 1e-14);
            assert!((pooled[6 * k + 5][1] - 0.35).abs() < 1e-14);
        }
        assert_eq!(greedy(&[[0.0, 1e-10, 0.0]; STATES]), [0; STATES]);
        assert_eq!(greedy(&[[0.0, 1.01e-10, 0.0]; STATES]), [1; STATES]);
    }
    #[test]
    fn counts_survive_early_readout() {
        let mut sweep = [0; 3 * STATES];
        for (i, cell) in sweep.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            cell[0] = (i / 6 % 3) as u8;
            cell[1] = (-1_i8) as u8;
            cell[2] = if i % 6 >= 4 {
                255
            } else {
                (i - i % 2 + 3) as u8
            };
        }
        let x = [-1.0, -0.75, -0.5, 0.5, 1.0];
        let mut counts = [[[0; 3]; 3]; STATES];
        observe(&mut counts, &sweep);
        let old = Stats::build(&x, &counts);
        for i in 0..5 {
            let _ = readout(i, &x, &counts, &old);
        }
        observe(&mut counts, &sweep);
        for (i, row) in counts.iter().enumerate() {
            assert_eq!(row[i / 6 % 3], [2, -2, if i % 6 >= 4 { 0 } else { 2 }]);
        }
    }
}
