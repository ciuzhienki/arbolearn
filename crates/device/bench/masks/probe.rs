//! Compare two unmodified scan implementations with deterministic inputs.
#![allow(dead_code, unused_imports)]

mod candidate;
mod control;
mod game;
mod othello;
mod rng;
mod tictactoe;
mod utility;

use game::Game;
use rng::Rng;
use std::{hint::black_box, time::Instant};

const BLOCKS: usize = 16;
const SAMPLES: usize = 41;
const SEED: u64 = 20261227;

struct Case {
    family: &'static str,
    name: &'static str,
    width: usize,
    data: Vec<f64>,
    rows: usize,
    legal: usize,
    dense: usize,
    terminal: usize,
    fingerprint: u64,
    sweeps: usize,
}

// Compare both modes even for terminal and invalid rows. Across machines the fingerprint covers inputs and valid outputs, excluding undefined NaN payloads.
fn check(data: &[f64], offset: usize, width: usize, fingerprint: &mut u64) {
    let mut hash =
        |v: u64| *fingerprint = fingerprint.rotate_left(9).wrapping_mul(0x9e3779b97f4a7c15) ^ v;
    for &w in &data[offset..offset + width] {
        hash(w.to_bits());
    }
    for chance in [false, true] {
        let a = control::scan(data, offset, width, chance);
        let b = candidate::scan(data, offset, width, chance);
        let bits = |(ok, count, scale, total, end): (bool, u32, f64, f64, usize)| {
            (ok, count, scale.to_bits(), total.to_bits(), end)
        };
        assert_eq!(
            bits(a),
            bits(b),
            "width {width}, offset {offset}, chance {chance}"
        );
        hash(u64::from(a.0));
        if a.0 {
            hash(u64::from(a.1));
            hash(a.2.to_bits());
            hash(a.3.to_bits());
            hash(a.4 as u64);
            for &w in &data[offset..offset + width] {
                let x = control::normalized_prior(w, a.2, a.3, a.1);
                let y = candidate::normalized_prior(w, b.2, b.3, b.1);
                assert_eq!(x.to_bits(), y.to_bits());
                assert_eq!((x as f32).to_bits(), (y as f32).to_bits());
                hash(x.to_bits());
            }
        }
    }
}

fn adversarial() {
    let mut fingerprint = 0;
    let mut rows = 0;
    for n in [0usize, 1, 2, 3, 5, 9, 17, 32, 65, 128, 129, 257, 1021, 4097] {
        let mut data = vec![f64::NAN; n + 2];
        let low = 2.0 * n as f64 * f64::MIN_POSITIVE;
        let high = f64::MAX / (2.0 * n.max(1) as f64);
        for fill in [
            -1.,
            -0.,
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
            1.,
            f64::MAX,
        ] {
            for pos in [0, n / 2, n.saturating_sub(1)] {
                for weight in [
                    -1.,
                    -0.125,
                    -0.,
                    0.,
                    1.,
                    low.next_down(),
                    low,
                    low.next_up(),
                    high.next_down(),
                    high,
                    high.next_up(),
                    f64::NAN,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                ] {
                    data[1..n + 1].fill(fill);
                    if n > 0 {
                        data[1 + pos] = weight;
                    }
                    check(&data, 1, n, &mut fingerprint);
                    rows += 1;
                }
            }
        }
    }
    debug_assert_eq!(fingerprint, 0xeaf2_f285_9468_ce6a);
    eprintln!("edge_rows={rows} modes=2 fingerprint={fingerprint:016x}");
}

impl Case {
    fn new(family: &'static str, name: &'static str, width: usize, data: Vec<f64>) -> Self {
        let rows = data.len() / width;
        assert!(rows > 0 && data.len() == rows * width);
        let (mut legal, mut dense, mut terminal, mut fingerprint) = (0, 0, 0, 0);
        for (i, row) in data.chunks_exact(width).enumerate() {
            let support = row.iter().filter(|&&w| w >= 0.).count();
            legal += support;
            dense += usize::from(support == width);
            terminal += usize::from(support == 0);
            check(&data, i * width, width, &mut fingerprint);
        }
        Self {
            family,
            name,
            width,
            data,
            rows,
            legal,
            dense,
            terminal,
            fingerprint,
            sweeps: 1,
        }
    }

    fn game<G: Game<Action = u8> + Copy>(
        name: &'static str,
        start: G,
        width: usize,
        games: usize,
        rng: &mut Rng,
    ) -> Self {
        let mut data = Vec::new();
        let mut moves = Vec::new();
        for _ in 0..games {
            let mut state = start;
            loop {
                moves.clear();
                state.legal_actions(&mut moves);
                let base = data.len();
                data.resize(base + width, -1.);
                for &a in &moves {
                    data[base + usize::from(a)] = 1.;
                }
                let Some(i) = rng.index(moves.len()) else {
                    assert!(state.outcome().is_some());
                    break;
                };
                state.play(moves[i]);
            }
        }
        Self::new("game", name, width, data)
    }

    fn synthetic(family: &'static str, name: &'static str, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let rows = (2048 / width).clamp(4, 128);
        let mut data = Vec::with_capacity(rows * width);
        for row in 0..rows {
            let peak = rng.index(width).unwrap();
            for i in 0..width {
                let draw = rng.open01();
                let weight = if i == peak { 1. } else { draw };
                let value = match name {
                    "dense" => weight,
                    "first" if i == 0 => -1.,
                    "last" if i + 1 == width => -1.,
                    "half" if i >= width.div_ceil(2) => -1.,
                    "gaps" if (row + i) % 7 == 5 => -1.,
                    "first" | "last" | "half" | "gaps" => weight,
                    "terminal" => -1.,
                    "zero" => 0.,
                    "tiny" => f64::from_bits(1 + (draw * 4096.) as u64),
                    "huge" => f64::MAX * weight,
                    "mixed" => match row % 11 {
                        0 => -1.,
                        1 => 0.,
                        2..=5 if (i + row) % 3 == 0 => -1.,
                        6..=7 if i + 1 == width => -1.,
                        _ => weight,
                    },
                    _ => unreachable!(),
                };
                data.push(value);
            }
        }
        Self::new(family, name, width, data)
    }

    #[inline(never)]
    fn time<const CANDIDATE: bool>(&self) -> u64 {
        let start = Instant::now();
        for _ in 0..self.sweeps {
            let data = black_box(self.data.as_slice());
            for i in 0..self.rows {
                let x = if CANDIDATE {
                    candidate::scan(data, i * self.width, self.width, false)
                } else {
                    control::scan(data, i * self.width, self.width, false)
                };
                black_box(x);
            }
        }
        start.elapsed().as_nanos() as u64
    }

    fn warm(&mut self) {
        // Fixed work per pair, calibrated on the faster build.
        while self.time::<false>().min(self.time::<true>()) < 40_000 && self.sweeps < (1 << 18) {
            self.sweeps *= 2;
        }
        for _ in 0..4 {
            black_box(self.time::<true>());
            black_box(self.time::<false>());
        }
    }
}

fn main() {
    adversarial();
    let mut rng = Rng::new(SEED);
    let mut cases = vec![
        Case::game("ttt", tictactoe::TicTacToe::default(), 9, 64, &mut rng),
        Case::game("othello", othello::Othello::new(), 65, 8, &mut rng),
    ];
    for width in [2, 5, 17, 65, 129, 1021] {
        for (family, shape) in [
            ("dense", "dense"),
            ("mask", "first"),
            ("mask", "last"),
            ("mask", "half"),
            ("mask", "gaps"),
            ("mixed", "mixed"),
            ("zero", "terminal"),
            ("zero", "zero"),
            ("extreme", "tiny"),
            ("extreme", "huge"),
        ] {
            cases.push(Case::synthetic(family, shape, width, SEED + width as u64));
        }
    }
    // The quick check also pins the reference data when both scans compile to identical code.
    debug_assert_eq!(
        cases
            .iter()
            .fold(0_u64, |h, c| h.rotate_left(9) ^ c.fingerprint),
        0x99dc_42b9_08be_2eb3
    );
    eprintln!(
        "verified_cases={} rows={} modes=2 seed={SEED}",
        cases.len(),
        cases.iter().map(|c| c.rows).sum::<usize>()
    );
    if std::env::args().any(|arg| arg == "--check") {
        return;
    }
    for case in &mut cases {
        case.warm();
    }
    println!(
        "family,name,width,rows,legal,dense,terminal,fingerprint,sweeps,block,order,control,candidate"
    );
    let mut order: Vec<_> = (0..cases.len()).collect();
    for block in 0..BLOCKS {
        rng.shuffle(&mut order);
        for &id in &order {
            let c = &cases[id];
            let first = (block + id) % 2 == 0;
            let mut control = [0; SAMPLES];
            let mut candidate = [0; SAMPLES];
            for sample in 0..SAMPLES {
                if first {
                    control[sample] = c.time::<false>();
                    candidate[sample] = c.time::<true>();
                } else {
                    candidate[sample] = c.time::<true>();
                    control[sample] = c.time::<false>();
                }
            }
            let times =
                |v: [u64; SAMPLES]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
            println!(
                "{},{},{},{},{},{},{},{:016x},{},{block},{},{},{}",
                c.family,
                c.name,
                c.width,
                c.rows,
                c.legal,
                c.dense,
                c.terminal,
                c.fingerprint,
                c.sweeps,
                if first { "AB" } else { "BA" },
                times(control),
                times(candidate)
            );
        }
    }
}
