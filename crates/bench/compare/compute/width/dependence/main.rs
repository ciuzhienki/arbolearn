//! Time independent search decisions with known overlap in the forecast samples.

use arbolearn::{
    model::{self, Evaluator, ModelSearch, Prediction, Transition},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use std::{
    cmp::Reverse,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FULL: u128 = 10_000_u128.pow(8);
const LIMIT: u128 = FULL / 100 * 95;
const SCALE: i32 = 46_966_920;
const LEVELS: [u8; 8] = [2, 3, 4, 5, 6, 8, 12, 16];
const METHODS: [&str; 8] = [
    "zero", "w2", "w4", "w8", "nominal", "count", "gain", "shift",
];
include!(env!("DEPENDENCE_PLANNER"));

#[derive(Clone, Copy)]
struct Observations {
    seed: u64,
    n: u8,
    shared: u8,
    a: [u8; 32],
    b: [u8; 32],
    paid: [u16; 32],
}

fn draw(rng: &mut Rng) -> Result<Observations> {
    let n = [2, 3, 8][rng.index(3).ok_or("menu size")?];
    let shared = [0, n / 2, n][rng.index(3).ok_or("overlap")?];
    let rates: [f64; 32] = std::array::from_fn(|_| rng.open01());
    let mut trials = Rng::new(rng.next_u64());
    let mut bits = |size| {
        rates.map(|p| (0..size).fold(0u16, |v, j| v | (u16::from(trials.open01() < p) << j)))
    };
    Ok(Observations {
        seed: rng.next_u64(),
        n,
        shared,
        a: bits(n).map(|x| x as u8),
        b: bits(n).map(|x| x as u8),
        paid: bits(16),
    })
}

fn prefix(j: u8) -> u8 {
    ((1u16 << j) - 1) as u8
}

struct Forecast {
    n: u8,
    nominal: u8,
    count: [u8; 32],
    level: usize,
}

fn fit(x: &Observations) -> Result<Forecast> {
    let n = 2 * x.n - x.shared;
    let level = LEVELS
        .iter()
        .position(|&v| v == n)
        .ok_or("unknown precision")?;
    let keep = !prefix(x.shared);
    let count = std::array::from_fn(|i| (x.a[i].count_ones() + (x.b[i] & keep).count_ones()) as u8);
    Ok(Forecast {
        n,
        nominal: x.n,
        count,
        level,
    })
}

struct Contract<'a> {
    forecast: &'a Forecast,
    paid: &'a [u16; 32],
}

struct Input<'a> {
    seed: u64,
    q: [u8; 32],
    model: Contract<'a>,
}

impl Model<usize, usize> for &Contract<'_> {
    type Handle = usize;
    type Utility = f64;

    fn initial(
        &mut self,
        observations: &[&Discrete<usize, usize>],
        out: &mut Vec<Prediction<usize, usize, f64>>,
    ) {
        assert_eq!(observations.len(), 1);
        let f = self.forecast;
        let values = f.count.map(f64::from);
        let logits = standardize(&values);
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        out.push(Prediction::Decision {
            handle: 0,
            player: 0,
            value: 9. * values.into_iter().fold(0., f64::max) / f64::from(f.n),
            actions: (0..32).collect(),
            priors: logits.into_iter().map(|x| (x - top).exp() as f32).collect(),
        });
    }
}

impl Evaluator<usize, usize, f64> for &Contract<'_> {
    fn evaluate(
        &mut self,
        batch: &[&model::Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        assert_eq!(batch.len(), 1);
        let x = batch[0];
        let (i, reward) = if x.parent == 0 {
            (x.action, 0.)
        } else {
            assert_eq!(x.action, 0);
            let i = x.parent - 1;
            (i, f64::from(self.paid[i].count_ones()) / 16.)
        };
        out.push(Transition {
            reward,
            discount: 0.9,
            child: Prediction::Decision {
                handle: i + 1,
                player: 0,
                value: 10. * f64::from(self.forecast.count[i]) / f64::from(self.forecast.n),
                actions: vec![0],
                priors: vec![1.],
            },
        });
    }
}

fn choose(n: usize, r: usize) -> usize {
    if n < r {
        return 0;
    }
    (1..=r).fold(1, |v, i| v * (n + 1 - i) / i)
}

fn profile([a, b, c, d]: [u8; 4]) -> usize {
    // Count the previous sorted profiles in the four nested loops of `gain_table`.
    choose(usize::from(a) + 3, 4)
        + choose(usize::from(b) + 2, 3)
        + choose(usize::from(c) + 1, 2)
        + usize::from(d)
}

fn gain_table(n: usize, risk: &Table) -> Vec<u32> {
    let cdf = (0..=n)
        .map(|k| {
            let mut v = 0.;
            (0..=n + 16)
                .map(|s| {
                    if (k..=k + 16).contains(&s) {
                        let h = s - k;
                        v += (choose(k + h, h) * choose(n - k + 16 - h, 16 - h)) as f64
                            / choose(n + 17, 16) as f64;
                    }
                    v
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut result = Vec::new();
    for a in 0..=n {
        for b in 0..=a {
            for c in 0..=b {
                for d in 0..=c {
                    let mut value = 0.;
                    let mut last = 0.;
                    for s in 0..=b + 16 {
                        let next = cdf[b][s] * cdf[c][s] * cdf[d][s];
                        let mut old = 0.;
                        for (t, row) in risk.iter().enumerate().take(s) {
                            let f = cdf[a][t];
                            if row[s] <= 500 {
                                value += (next - last) * (f - old) * (s - t) as f64;
                            }
                            old = f;
                        }
                        last = next;
                    }
                    result.push((9_000_000. * value / (n + 18) as f64).round() as u32);
                }
            }
        }
    }
    result
}

fn assign(rows: &[Forecast], name: &str, budget: usize, gains: &[Vec<u32>]) -> Result<[u8; 8]> {
    let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
    let width = match name {
        "zero" => return Ok([0; 8]),
        "w2" => 2,
        "w4" => 4,
        "w8" => 8,
        "nominal" => {
            order.sort_by_key(|&i| rows[i].nominal);
            4
        }
        "count" | "shift" => {
            order.sort_by_key(|&i| rows[i].n);
            4
        }
        "gain" => {
            let points = order.map(|i| {
                let mut values = rows[i].count;
                values.sort_unstable_by(|x, y| y.cmp(x));
                gains[rows[i].level][profile([values[0], values[1], values[2], values[3]])]
            });
            order.sort_by_key(|&i| Reverse(points[i]));
            4
        }
        _ => return Err("unknown schedule".into()),
    };
    let mut widths = [0; 8];
    for &i in &order[..budget / (2 * width)] {
        widths[i] = width as u8;
    }
    if name == "shift" {
        widths.rotate_left(1);
    }
    Ok(widths)
}

fn protect(rows: &[Forecast], moves: &mut [Choice], tables: &[Table]) -> u8 {
    let mut positive = 0;
    let items = rows
        .iter()
        .zip(moves.iter())
        .enumerate()
        .map(|(i, (f, c))| {
            if c.candidate == c.fallback {
                return Offer { gain: 0, risk: 0 };
            }
            positive |= 1 << i;
            let gain = i32::from(c.best - c.base) * (SCALE / (i32::from(f.n) + 18));
            let risk = tables[f.level][usize::from(c.base)][usize::from(c.best)];
            Offer { gain, risk }
        })
        .collect::<Vec<_>>();
    let mask = optimize(&items, positive);
    for (i, c) in moves.iter_mut().enumerate() {
        if mask >> i & 1 != 0 {
            c.played = c.candidate;
        }
    }
    mask
}

struct Record {
    times: [u128; 6],
    mask: u8,
    cells: [[u8; 14]; 8],
}

fn decide(
    data: &[Observations],
    name: &str,
    budget: usize,
    risks: &[Table],
    gains: &[Vec<u32>],
) -> Result<Record> {
    let start = Instant::now();
    let rows = data.iter().map(fit).collect::<Result<Vec<_>>>()?;
    let fitted = Instant::now();
    let plan = assign(&rows, name, budget, gains)?;
    let scheduled = Instant::now();
    let mut moves = data
        .iter()
        .zip(&rows)
        .zip(plan)
        .map(|((x, f), w)| {
            let input = Input {
                seed: x.seed,
                q: f.count,
                model: Contract {
                    forecast: f,
                    paid: &x.paid,
                },
            };
            play(&input, f, w)
        })
        .collect::<Result<Vec<_>>>()?;
    let played = Instant::now();
    let mask = if name == "zero" {
        0
    } else {
        protect(&rows, &mut moves, risks)
    };
    let guarded = Instant::now();
    let cells = std::array::from_fn(|i| {
        let c = &moves[i];
        let mut cell = [0; 14];
        cell[..6].copy_from_slice(&[
            c.fallback as u8,
            c.candidate as u8,
            c.played as u8,
            c.visits as u8,
            c.initial as u8,
            c.recurrent as u8,
        ]);
        cell[6..6 + c.hits.len()].copy_from_slice(&c.hits);
        cell
    });
    drop(moves);
    drop(rows);
    let end = Instant::now();
    let times = [
        end - start,
        fitted - start,
        scheduled - fitted,
        played - scheduled,
        guarded - played,
        end - guarded,
    ]
    .map(|d| d.as_nanos());
    Ok(Record { times, mask, cells })
}

fn collect(out: &mut impl Write, job: &str, risks: &[Table], gains: &[Vec<u32>]) -> Result<()> {
    let fields = job.split('\t').collect::<Vec<_>>();
    let &[panel, index, seed] = fields.as_slice() else {
        return Err("invalid task".into());
    };
    let index = index.parse::<usize>()?;
    let seed = seed.parse::<u64>()?;
    let mut rng = Rng::new(seed);
    let start = Instant::now();
    let overlap = (0..8).map(|_| draw(&mut rng)).collect::<Result<Vec<_>>>()?;
    let mut independent = overlap.clone();
    let mut overlap = overlap;
    for (raw, mixed) in independent.iter_mut().zip(&mut overlap) {
        raw.shared = 0;
        let shared = prefix(mixed.shared);
        for (i, v) in mixed.b.iter_mut().enumerate() {
            *v = (*v & !shared) | (mixed.a[i] & shared);
        }
    }
    let draw_ns = start.elapsed().as_nanos();
    let mut results = Vec::with_capacity(32);
    for offset in 0..4 {
        let cell = (index / 8 + offset) % 4;
        let budget = 16 * (1 + cell % 2);
        let (condition, data) = if cell < 2 {
            ("independent", &independent)
        } else {
            ("overlap", &overlap)
        };
        for j in [0, 1, 7, 2, 6, 3, 5, 4] {
            let name = METHODS[(index + j) % 8];
            results.push((
                condition,
                budget,
                name,
                decide(data, name, budget, risks, gains)?,
            ));
        }
    }
    writeln!(out, "P\t{panel}\t{index}\t{seed}\t{draw_ns}")?;
    for (x, mixed) in independent.iter().zip(&overlap) {
        write!(out, "R\t{}\t{}\t{}", x.n, mixed.shared, x.seed)?;
        for i in 0..32 {
            write!(out, "\t{},{},{}", x.a[i], x.b[i], x.paid[i])?;
        }
        writeln!(out)?;
    }
    for (condition, budget, name, record) in results {
        write!(out, "D\t{condition}\t{budget}\t{name}\t{}", record.mask)?;
        for t in record.times {
            write!(out, "\t{t}")?;
        }
        for c in record.cells {
            write!(out, "\t{}", c[0])?;
            for v in &c[1..6 + usize::from(c[3] / 2)] {
                write!(out, ",{v}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let risks = LEVELS.map(|n| table(usize::from(n) + 16));
    let built = Instant::now();
    let gains = std::array::from_fn::<_, 8, _>(|i| gain_table(usize::from(LEVELS[i]), &risks[i]));
    let end = Instant::now();
    write!(
        out,
        "T\t{}\t{}",
        (built - start).as_nanos(),
        (end - built).as_nanos()
    )?;
    for x in risks.iter().flatten().flatten() {
        write!(out, "\t{x}")?;
    }
    for g in gains.iter().flatten() {
        write!(out, "\t{g}")?;
    }
    writeln!(out)?;
    for line in io::stdin().lock().lines() {
        collect(&mut out, &line?, &risks, &gains)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn every_profile_has_one_index() {
    for n in LEVELS {
        let mut i = 0;
        for a in 0..=n {
            for b in 0..=a {
                for c in 0..=b {
                    for d in 0..=c {
                        assert_eq!(profile([a, b, c, d]), i);
                        i += 1;
                    }
                }
            }
        }
        assert_eq!(i, choose(usize::from(n) + 4, 4));
        assert_eq!(SCALE % (i32::from(n) + 18), 0);
    }
}

#[test]
fn duplicate_and_hidden_observations() -> Result<()> {
    let mut x = draw(&mut Rng::new(42))?;
    x.shared = x.n;
    let a = fit(&x)?;
    x.b.fill(255);
    x.paid.fill(0);
    let b = fit(&x)?;
    assert_eq!(a.count, b.count);
    let rows = (0..8).map(|_| fit(&x)).collect::<Result<Vec<_>>>()?;
    assert_eq!(assign(&rows, "count", 16, &[])?, [4, 4, 0, 0, 0, 0, 0, 0]);
    let d = decide(&[x; 8], "zero", 16, &[], &[])?;
    assert!(d.cells.iter().all(|c| c[0] == c[2] && c[3..6] == [0, 1, 0]));
    x.paid.fill(u16::MAX);
    let m = play(
        &Input {
            seed: x.seed,
            q: a.count,
            model: Contract {
                forecast: &a,
                paid: &x.paid,
            },
        },
        &a,
        8,
    )?;
    assert_eq!(m.hits, [16; 8]);
    assert_eq!(
        (m.fallback, m.initial, m.recurrent, m.visits),
        (usize::from(d.cells[0][0]), 1, 16, 16)
    );
    Ok(())
}
