//! Two sparse observations per shared continuation vector.

use crate::{Board, WIDTH as W, expand};
use std::{array, fs, io::Write, path::Path, time::Instant};

const START: u32 = 0x4e4e0000;
const I: usize = 88;
const H: usize = 96;
const B: usize = 128;
const ROWS: usize = 128 * 8 * W;
const HEAD: usize = (I + 1) * H;
const BIAS: usize = HEAD + W * H;
const PARAMETERS: usize = BIAS + W;

struct Stream(u64);

impl Stream {
    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, n: usize) -> usize {
        let n = n as u64;
        loop {
            let z = self.draw();
            if z >= n.wrapping_neg() % n {
                return (z % n) as usize;
            }
        }
    }
}

fn station(h: usize, j: usize) -> usize {
    8 * ((h / 8 + j / 8) % 4) + (h + j) % 8
}

fn features(board: &Board, t: usize, h: usize, local: impl Fn(usize) -> i32) -> [f32; I] {
    let row = board.row(t * 1024 + h * 32 + h);
    let mut x = [0.; I];
    x[0] = row[64];
    for (j, v) in x[1..32].iter_mut().enumerate() {
        *v = local(station(h, j + 1)) as f32 / 8.;
    }
    x[32..64].copy_from_slice(&row[32..64]);
    x[64..].copy_from_slice(&row[72..]);
    x
}

struct Example {
    x: [f32; I],
    offsets: [usize; 2],
    target: [f32; 2],
}

fn examples() -> Vec<Example> {
    let mut data = Vec::with_capacity(ROWS);
    for seed in START..START + 128 {
        let board = Board::new(seed);
        let mut local = vec![0; 8192];
        let mut best = vec![0; 8192];
        expand(&board, |s, l, v, _| {
            local[s] = l;
            best[s] = v;
        });
        for t in 0..8 {
            for h in 0..32 {
                let first = t * 1024 + h * W;
                let mut rng = Stream(
                    0xb477_0000_0000_0000 | (u64::from(seed) << 16) | ((t as u64) << 8) | h as u64,
                );
                let (i, j) = (rng.index(32), rng.index(31));
                let offsets = [i, j + usize::from(j >= i)];
                let target = offsets.map(|k| {
                    let s = first + station(h, k);
                    (best[s] - local[s]) as f32 / 32.
                });
                data.push(Example {
                    x: features(&board, t, h, |a| local[first + a]),
                    offsets,
                    target,
                });
            }
        }
    }
    assert_eq!(data.len(), ROWS);
    data
}

pub(super) struct Net(Vec<f32>);

impl Net {
    fn initial() -> Self {
        let mut r = Stream(0x9e16_b34f_c59a_87d2);
        let mut w = vec![0.; PARAMETERS];
        let mut next = || ((r.draw() >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
        for a in &mut w[..I * H] {
            *a = next() / 8.;
        }
        for a in &mut w[HEAD..BIAS] {
            *a = next() / 16.;
        }
        Self(w)
    }

    pub(super) fn read(path: &Path) -> Self {
        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes.len(), PARAMETERS * 4);
        Self(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        )
    }

    fn hidden(&self, x: &[f32; I]) -> [f32; H] {
        let mut hidden: [f32; H] = self.0[I * H..HEAD].try_into().unwrap();
        for (&v, w) in x.iter().zip(self.0[..I * H].as_chunks::<H>().0) {
            for k in 0..H {
                hidden[k] = v.mul_add(w[k], hidden[k]);
            }
        }
        hidden.map(|h| h.max(0.))
    }

    fn score(&self, h: &[f32; H], j: usize) -> f32 {
        let p = HEAD + j * H;
        self.0[p..p + H]
            .iter()
            .zip(h)
            .fold(self.0[BIAS + j], |y, (&w, &x)| x.mul_add(w, y))
    }

    pub(super) fn continuation(&self, board: &Board, h: usize) -> [f64; W] {
        let x = features(board, 1, h, |a| crate::local(board, h, a));
        let z = self.hidden(&x);
        let mut row = [0.; W];
        for (j, &l) in x[..W].iter().enumerate() {
            row[station(h, j)] = f64::from(l) * 8. + 32. * f64::from(self.score(&z, j));
        }
        row
    }

    fn backward(&self, e: &Example, gap: bool, grad: &mut [f32]) -> f64 {
        let z = self.hidden(&e.x);
        let [a, b] = e.offsets;
        let u = self.score(&z, a) - e.target[0];
        let v = self.score(&z, b) - e.target[1];
        let (error, deriv) = if gap {
            (f64::from(u - v).powi(2), [u - v, v - u])
        } else {
            (f64::from(u).powi(2) + f64::from(v).powi(2), [u, v])
        };
        let mut dh = [0.; H];
        for (j, d) in e.offsets.into_iter().zip(deriv) {
            let d = d * 0.5;
            grad[BIAS + j] += d;
            for k in 0..H {
                let i = HEAD + j * H + k;
                grad[i] = d.mul_add(z[k], grad[i]);
                dh[k] = d.mul_add(self.0[i], dh[k]);
            }
        }
        for k in 0..H {
            if z[k] == 0. {
                dh[k] = 0.;
            }
            grad[I * H + k] += dh[k];
        }
        for (&x, row) in e.x.iter().zip(grad[..I * H].as_chunks_mut::<H>().0) {
            for k in 0..H {
                row[k] = x.mul_add(dh[k], row[k]);
            }
        }
        error / 4.
    }
}

fn train(data: &[Example], gap: bool) -> (Net, [f64; 16]) {
    let mut model = Net::initial();
    let [mut g, mut m, mut v] = array::from_fn(|_| vec![0_f32; PARAMETERS]);
    let (mut a, mut b) = (1_f64, 1_f64);
    let mut order: Vec<_> = (0..data.len()).collect();
    let mut rng = Stream(0x8a64_e97b_13d0_52c1);
    let losses = array::from_fn(|epoch| {
        for i in (1..data.len()).rev() {
            order.swap(i, rng.index(i + 1));
        }
        let rate = if epoch < 12 { 0.002 } else { 0.0005 };
        let mut loss = 0.;
        for batch in order.as_chunks::<B>().0 {
            for &j in batch {
                loss += model.backward(&data[j], gap, &mut g);
            }
            a *= 0.9;
            b *= 0.999;
            let (ca, cb) = ((1. / (1. - a)) as f32, (1. / (1. - b)) as f32);
            for i in 0..PARAMETERS {
                let d = g[i] / B as f32;
                g[i] = 0.;
                m[i] = 0.9 * m[i] + 0.1 * d;
                v[i] = 0.999 * v[i] + 0.001 * (d * d);
                model.0[i] -= rate * (ca * m[i]) / ((cb * v[i]).sqrt() + 1e-8);
            }
        }
        assert!(loss.is_finite() && model.0.iter().all(|x| x.is_finite()));
        loss / data.len() as f64
    });
    (model, losses)
}

pub(super) fn fit(folder: &Path, out: &mut impl Write) {
    let start = Instant::now();
    let data = examples();
    eprintln!("examples {}", start.elapsed().as_nanos());
    for e in &data {
        let [i, j] = e.offsets;
        let [x, y] = e.target.map(|v| (v * 32.) as i32);
        writeln!(out, "{i} {j} {x} {y}").unwrap();
    }
    for (gap, name) in [(false, "M"), (true, "G")] {
        let start = Instant::now();
        let (model, losses) = train(&data, gap);
        let ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let file = folder.join(format!("{name}.f32"));
        let mut f = fs::File::create_new(&file).unwrap();
        let payload: Vec<_> = model.0.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&payload).unwrap();
        f.sync_all().unwrap();
        assert_eq!(Net::read(&file).0, model.0);
        eprintln!("{name} {ns} {}", start.elapsed().as_nanos());
        for loss in losses {
            writeln!(out, "{name} {loss}").unwrap();
        }
    }
}

#[cfg(test)]
#[path = "fit_test.rs"]
mod tests;
