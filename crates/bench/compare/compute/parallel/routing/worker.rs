//! Paired simulator. One model call is a full batch of independent conditional draws.

mod weights;

use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use weights::{Sum, assignment, controls, product};

#[cfg(test)]
mod tests;

const TRIALS: usize = 4096;
const LAWS: [Law; 5] = [
    Law::Noise,
    Law::Reverse,
    Law::Scarce,
    Law::Slope,
    Law::Exact,
];

#[derive(Clone, Copy)]
enum Law {
    Noise,
    Reverse,
    Scarce,
    Slope,
    Exact,
}

impl Law {
    fn upper(self, x: f64) -> bool {
        x >= if matches!(self, Self::Scarce) {
            63. / 64.
        } else {
            0.5
        }
    }

    fn outcome(self, x: f64, u: f64) -> f64 {
        let flip = |p| if u < p { 1. } else { 0. };
        match self {
            Self::Noise if self.upper(x) => 0.5,
            Self::Scarce if self.upper(x) => 0.75,
            Self::Noise | Self::Scarce => flip(3. / 8.),
            Self::Reverse if self.upper(x) => flip(21. / 40.),
            Self::Reverse => 0.5,
            Self::Slope => flip(x),
            Self::Exact => x,
        }
    }

    fn score(self, x: f64) -> f64 {
        match self {
            Self::Slope | Self::Exact => x,
            _ => f64::from(self.upper(x)),
        }
    }
}

// One counter for each (panel, trial, source, label, draw). Large counts on an
// individual label cannot change the random numbers at another label.
struct Draws(u64);

impl Draws {
    fn word(&self, k: usize) -> u64 {
        let mut z = self
            .0
            .wrapping_add((k as u64).wrapping_mul(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn uniform(&self, k: usize) -> f64 {
        (self.word(k) >> 11) as f64 * (1. / (1_u64 << 53) as f64)
    }

    fn new(seed: u64, panel: usize, trial: usize) -> Self {
        assert!(trial < TRIALS && panel < 60);
        let start = ((panel * TRIALS + trial) as u64) << 24;
        Self(seed.wrapping_add(start.wrapping_mul(0x9e3779b97f4a7c15)))
    }

    fn route(&self, slot: usize, n: usize) -> usize {
        // All candidate counts are powers of two.
        ((u128::from(self.word((1 << 23) + slot)) * n as u128) >> 64) as usize
    }

    fn proposal(&self, index: usize) -> f64 {
        self.uniform((1 << 22) + index)
    }

    fn noise(&self, index: usize, k: usize) -> f64 {
        self.uniform(index * 2048 + k)
    }
}

struct ResultRow {
    // Three numbers per policy, in order Random, Mean, Fixed, Series and One.
    values: [[f64; 3]; 5],
    empty: u16,
    extra: u16,
    single: u16,
    missed: bool,
}

impl ResultRow {
    fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&self.empty.to_le_bytes())?;
        out.write_all(&self.extra.to_le_bytes())?;
        out.write_all(&self.single.to_le_bytes())?;
        out.write_all(&[u8::from(self.missed)])?;
        for value in self.values.iter().flatten() {
            out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }
}

fn evaluate(law: Law, rate: usize, b: usize, rng: &Draws) -> ResultRow {
    let m = b.min(2.max(rate * rate / 4));
    let n = b / m;
    assert!(n.is_power_of_two() && n * m == b && b <= 2048);
    let rate = rate as f64;
    let labels: Vec<_> = (0..n).map(|i| rng.proposal(i)).collect();
    let counts = assignment(n, (0..b).map(|i| rng.route(i, n)));
    let mut sums = [Sum::default(); 4];
    let mut values = Vec::with_capacity(m);
    let mut empty = 0;
    let mut extra = 0;
    let single = (b - counts[0].max(m)) as u16;
    let mut one = 0.;
    for (i, (&x, k)) in labels.iter().zip(counts).enumerate() {
        empty += u16::from(k == 0);
        extra += k.saturating_sub(m) as u16;
        values.clear();
        // Reading both prefixes computes their common part only once.
        values.extend((0..k.max(m)).map(|j| law.outcome(x, rng.noise(i, j))));
        if i == 0 {
            one = values
                .iter()
                .copied()
                .chain((values.len()..b).map(|j| law.outcome(x, rng.noise(0, j))))
                .sum::<f64>()
                / b as f64;
        }
        let random = product(&values[..k], rate, m);
        let [mean, fixed, series] = controls(&values[..m], rate);
        let f = law.score(x);
        for (s, w) in sums.iter_mut().zip([random, mean, fixed, series]) {
            s.add(w, f);
        }
    }
    let first = labels[0];
    let [random, mean, fixed, series] = sums.map(|s| s.finish(n, law.score(first)));
    ResultRow {
        values: [
            random,
            mean,
            fixed,
            series,
            [law.score(first), 1., (rate * (one - 0.5)).exp()],
        ],
        empty,
        extra,
        single,
        missed: labels.iter().all(|&x| !law.upper(x)),
    }
}

fn collect(seed: u64, path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(b"ROUTES01")?;
    writer.write_all(&seed.to_le_bytes())?;
    let mut panel = 0;
    for law in LAWS {
        for rate in [2, 8, 16] {
            for b in [32, 128, 512, 2048] {
                for trial in 0..TRIALS {
                    evaluate(law, rate, b, &Draws::new(seed, panel, trial)).write(&mut writer)?;
                }
                panel += 1;
            }
        }
    }
    writer.flush()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "expected seed and a new record path");
    collect(args[1].parse().expect("u64 seed"), Path::new(&args[2]))
}
