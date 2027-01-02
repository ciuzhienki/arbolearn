//! Deterministic supervised value fit on a fixed, training-only Stations seed range.

pub mod model;
#[cfg(test)]
#[path = "train_test.rs"]
mod tests;

use model::{Board, H, I, Model, PARAMETERS, STATES, predict};
use std::{
    fmt::Write as _,
    fs::{self, File},
    io::Write as _,
    path::PathBuf,
    time::{Duration, Instant},
};

const START: u32 = 0x4e4e_0000;
const MAPS: usize = 128;
const PER_TURN: usize = 64;
const ROWS: usize = MAPS * 8 * PER_TURN;
const BATCH: usize = 128;
const EPOCHS: usize = 8;
const INITIAL: u64 = 0x9e16_b34f_c59a_87d2;
const SAMPLE: u64 = 0x7e34_5000_0000_0000;
const SHUFFLE: u64 = 0x8a64_e97b_13d0_52c1;

struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, n: usize) -> usize {
        let n = n as u64;
        let skip = n.wrapping_neg() % n;
        loop {
            let x = self.next();
            if x >= skip {
                return (x % n) as usize;
            }
        }
    }
}

// Keep all live state values in integer ticks. Only this training program
// computes them. The inference module has no reference to this routine.
fn labels(board: &Board) -> Vec<i32> {
    let mut value = vec![0; STATES];
    for s in (0..STATES - 1).rev() {
        let (t, p, h) = (s / 1024, s / 32 % 32, s % 32);
        let mut best = i32::MIN;
        for a in 0..32 {
            let next = if t == 7 {
                STATES - 1
            } else {
                (t + 1) * 1024 + h * 32 + a
            };
            best = best.max(board.gain(t, p, h, a) + value[next]);
        }
        value[s] = best;
    }
    value
}

fn sample(seed: u32, t: usize) -> [usize; PER_TURN] {
    let mut rng = Stream(SAMPLE | (u64::from(seed) << 8) | t as u64);
    let mut ids: [_; 1024] = std::array::from_fn(|i| t * 1024 + i);
    std::array::from_fn(|i| {
        ids.swap(i, i + rng.index(1024 - i));
        ids[i]
    })
}

struct Example {
    x: [f32; I],
    y: f32,
}

fn examples(log: &mut String) -> Vec<Example> {
    let start = Instant::now();
    let mut data = Vec::with_capacity(ROWS);
    let mut features = start.elapsed();
    let mut maps = Duration::ZERO;
    let mut targets = Duration::ZERO;
    for seed in START..START + MAPS as u32 {
        let start = Instant::now();
        let board = Board::new(seed);
        maps += start.elapsed();
        let start = Instant::now();
        let values = labels(&board);
        targets += start.elapsed();
        let start = Instant::now();
        for t in 0..8 {
            for s in sample(seed, t) {
                data.push(Example {
                    x: board.row(s),
                    y: values[s] as f32 / 32.,
                });
            }
        }
        features += start.elapsed();
    }
    assert_eq!(data.len(), ROWS);
    let solved = MAPS * (STATES - 1);
    writeln!(log, "maps\t{MAPS}\t0\t0\t-\t{}", maps.as_nanos()).unwrap();
    writeln!(
        log,
        "labels\t{solved}\t{}\t0\t-\t{}",
        solved * 32,
        targets.as_nanos()
    )
    .unwrap();
    writeln!(
        log,
        "features\t{ROWS}\t{}\t0\t-\t{}",
        ROWS * 32,
        features.as_nanos()
    )
    .unwrap();
    data
}

fn zero() -> Model {
    Model {
        w1: vec![0.; I * H],
        b1: vec![0.; H],
        w2: vec![0.; H],
        b2: 0.,
    }
}

fn initial() -> Model {
    let mut rng = Stream(INITIAL);
    let mut m = zero();
    let mut signed = || ((rng.next() >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
    for w in &mut m.w1 {
        *w = signed() / 8.;
    }
    for w in &mut m.w2 {
        *w = signed() / 16.;
    }
    m
}

// Differentiate half squared error. A zero preactivation has derivative zero.
fn accumulate(m: &Model, g: &mut Model, e: &Example) -> f64 {
    let mut hidden = [0.; H];
    let delta = m.forward(&e.x, &mut hidden) - e.y;
    g.b2 += delta;
    for (j, h) in hidden.iter_mut().enumerate() {
        g.w2[j] = delta.mul_add(*h, g.w2[j]);
        *h = if *h > 0. { delta * m.w2[j] } else { 0. };
        g.b1[j] += *h;
    }
    for (&x, row) in e.x.iter().zip(g.w1.as_chunks_mut::<H>().0) {
        for j in 0..H {
            row[j] = x.mul_add(hidden[j], row[j]);
        }
    }
    f64::from(delta).powi(2)
}

fn params(m: &mut Model) -> impl Iterator<Item = &mut f32> {
    m.w1.iter_mut()
        .chain(&mut m.b1)
        .chain(&mut m.w2)
        .chain(std::iter::once(&mut m.b2))
}

struct Adam {
    first: Vec<f32>,
    second: Vec<f32>,
    power1: f64,
    power2: f64,
}

impl Adam {
    fn new() -> Self {
        Self {
            first: vec![0.; PARAMETERS],
            second: vec![0.; PARAMETERS],
            power1: 1.,
            power2: 1.,
        }
    }

    fn step(&mut self, m: &mut Model, g: &mut Model, rate: f32) {
        self.power1 *= 0.9;
        self.power2 *= 0.999;
        let c1 = (1. / (1. - self.power1)) as f32;
        let c2 = (1. / (1. - self.power2)) as f32;
        for (i, (w, sum)) in params(m).zip(params(g)).enumerate() {
            let d = *sum / BATCH as f32;
            *sum = 0.;
            self.first[i] = 0.9 * self.first[i] + 0.1 * d;
            self.second[i] = 0.999 * self.second[i] + 0.001 * (d * d);
            *w -= rate * (c1 * self.first[i]) / ((c2 * self.second[i]).sqrt() + 1e-8);
        }
    }
}

fn score(log: &mut String, name: &str, data: &[Example], value: impl Fn(&Example) -> f32) {
    let start = Instant::now();
    let mse = data
        .iter()
        .map(|e| (f64::from(value(e)) - f64::from(e.y)).powi(2))
        .sum::<f64>()
        / data.len() as f64;
    let ns = start.elapsed().as_nanos();
    assert!(mse.is_finite());
    writeln!(log, "{name}\t{}\t0\t0\t{mse:.15e}\t{ns}", data.len()).unwrap();
}

fn train(log: &mut String, data: &[Example]) -> Model {
    let start = Instant::now();
    let mut model = initial();
    let mut grad = zero();
    let mut adam = Adam::new();
    let mut order: Vec<_> = (0..data.len()).collect();
    let mut rng = Stream(SHUFFLE);
    writeln!(log, "setup\t0\t0\t0\t-\t{}", start.elapsed().as_nanos()).unwrap();
    score(log, "immediate", data, |e| e.x[64] / 4.);
    score(log, "initial", data, |e| predict(&model, &e.x));
    assert!(order.len().is_multiple_of(BATCH));
    for epoch in 1..=EPOCHS {
        let start = Instant::now();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.index(i + 1));
        }
        let rate = if epoch <= 6 { 0.002 } else { 0.0005 };
        let mut loss = 0.;
        for batch in order.as_chunks::<BATCH>().0 {
            for &i in batch {
                loss += accumulate(&model, &mut grad, &data[i]);
            }
            adam.step(&mut model, &mut grad, rate);
        }
        let ns = start.elapsed().as_nanos();
        let mse = loss / data.len() as f64;
        assert!(mse.is_finite() && params(&mut model).all(|x| x.is_finite()));
        writeln!(
            log,
            "epoch{epoch}\t{}\t0\t{}\t{mse:.15e}\t{ns}",
            data.len(),
            data.len() / BATCH
        )
        .unwrap();
    }
    score(log, "final", data, |e| predict(&model, &e.x));
    model
}

fn save(model: &Model, path: &std::path::Path) -> std::io::Result<()> {
    let data: Vec<u8> = model
        .packed()
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut file = File::create_new(path)?;
    file.write_all(&data)?;
    file.sync_all()?;
    let restored = Model::read(path)?;
    assert!(
        restored
            .packed()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .eq(data)
    );
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().expect("provide an unused output directory"));
    assert!(args.next().is_none());
    fs::create_dir(&path)?;
    let start = Instant::now();
    let mut log = String::from("stage\trows\tedges\tupdates\tmse\tns\n");
    let data = examples(&mut log);
    let m = train(&mut log, &data);
    let save_start = Instant::now();
    save(&m, &path.join("stations.f32"))?;
    writeln!(log, "save\t0\t0\t0\t-\t{}", save_start.elapsed().as_nanos()).unwrap();
    writeln!(
        log,
        "total\t{ROWS}\t{}\t{}\t-\t{}",
        32 * (MAPS * (STATES - 1) + ROWS),
        EPOCHS * (ROWS / BATCH),
        start.elapsed().as_nanos()
    )
    .unwrap();
    let mut file = File::create_new(path.join("training.tsv"))?;
    file.write_all(log.as_bytes())?;
    file.sync_all()
}
