//! Search using only the aggregate counts of two forecasts with hidden overlap.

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
const SCALE: i32 = 5_460;
const LEVELS: [u8; 3] = [8, 10, 12];
const VIEWS: [&str; 4] = ["low", "prior", "mixed", "both"];
const METHODS: [&str; 12] = [
    "zero", "w2", "w4", "w8", "nominal", "equal", "raw", "moment", "ids", "proxy", "scaled",
    "eqsize",
];
include!(env!("LATENT_PLANNER"));

#[derive(Clone, Copy)]
struct Observations {
    seed: u64,
    n: u8,
    a: [u8; 32],
    b: [u8; 32],
    paid: [u16; 32],
}

struct View {
    rows: Vec<Observations>,
    ids: Vec<u16>,
}

fn draw(rng: &mut Rng, views: &mut [View]) -> Result<()> {
    let n = [4, 5, 6][rng.index(3).ok_or("menu size")?];
    let low = 0.125 + 0.25 * rng.open01();
    let high = rng.next_u64() & 1 != 0;
    let beta = rng.next_u64() & 1 != 0;
    let seed = rng.next_u64();
    let mut stream = Rng::new(rng.next_u64());
    let mut rows = [Observations {
        seed,
        n,
        a: [0; 32],
        b: [0; 32],
        paid: [0; 32],
    }; 4];
    let mut shared = [0; 4];
    for i in 0..32 {
        let first = stream.open01();
        let largest = first.max(stream.open01()).max(stream.open01());
        let rates = [first, if beta { largest } else { first }];
        for t in 0..n {
            let x = stream.open01();
            let y = stream.open01();
            let link = if t == 0 { 1. } else { stream.open01() };
            for (v, row) in rows.iter_mut().take(views.len()).enumerate() {
                let p = rates[v % 2];
                let copied = link < low + if v >= 2 && high { 0.5 } else { 0. };
                row.a[i] += u8::from(x < p);
                row.b[i] += u8::from((if copied { x } else { y }) < p);
                shared[v] += u16::from(copied);
            }
        }
        for j in 0..16 {
            let value = stream.open01();
            for (v, row) in rows.iter_mut().take(views.len()).enumerate() {
                row.paid[i] |= u16::from(value < rates[v % 2]) << j;
            }
        }
    }
    for (i, v) in views.iter_mut().enumerate() {
        v.rows.push(rows[i]);
        v.ids.push(shared[i]);
    }
    Ok(())
}

struct Forecast {
    n: u8,
    count: [u8; 32],
    a: [u8; 32],
    b: [u8; 32],
    level: usize,
}

fn fit(x: &Observations) -> Result<Forecast> {
    let n = 2 * x.n;
    let level = LEVELS
        .iter()
        .position(|&m| m == n)
        .ok_or("unknown nominal size")?;
    let count = std::array::from_fn(|i| x.a[i] + x.b[i]);
    Ok(Forecast {
        n,
        count,
        a: x.a,
        b: x.b,
        level,
    })
}

fn difference(x: &Forecast) -> u64 {
    x.a.iter()
        .zip(x.b)
        .map(|(&a, b)| u64::from(a.abs_diff(b)).pow(2))
        .sum()
}

fn variation(x: &Forecast) -> u64 {
    x.a.iter()
        .chain(&x.b)
        .map(|&k| u64::from(k * (x.n / 2 - k)))
        .sum()
}

fn effective(x: &Forecast, raw: bool) -> (u64, u64) {
    let n = u64::from(x.n / 2);
    let (top, bottom) = if raw {
        (3 * difference(x), 32 * n)
    } else {
        ((n - 1) * difference(x), variation(x))
    };
    if bottom == 0 {
        return (2 * n, 1);
    }
    if n * top < bottom {
        return (2 * n * n, 2 * n - 1);
    }
    (2 * n * bottom, 2 * bottom - top.min(bottom))
}

fn equal_size(x: &Forecast) -> (u64, u64) {
    let n = u64::from(x.n / 2);
    let matches = x.a.iter().zip(&x.b).filter(|(a, b)| a == b).count() as u64;
    // Uniform-prior equal-count probabilities with n independent pairs.
    let (a, b) = [(128, 315), (256, 693), (1024, 3003)][x.level];
    let divisor = 32 * (2 * b / 3 - a);
    let copy = (matches * b).saturating_sub(32 * a).min(divisor);
    (2 * n * n * divisor, n * divisor + (n - 1) * copy)
}

fn score(x: &Forecast, scaled: bool) -> u64 {
    let mut counts = x.count;
    counts.sort_unstable_by(|x, y| y.cmp(x));
    let n = f64::from(x.n);
    let l = if scaled {
        let (a, b) = effective(x, false);
        a as f64 / b as f64
    } else {
        n
    };
    let stats = |k| {
        let m = (f64::from(k) + 1.) / (n + 2.);
        (m, 16. * m * (1. - m) / ((l + 3.) * (l + 18.)))
    };
    let (p, v) = stats(counts[0]);
    let sum = counts[1..4]
        .iter()
        .map(|&k| {
            let (q, w) = stats(k);
            let gap = p - q;
            (gap * gap + v + w).sqrt() - gap
        })
        .sum::<f64>();
    (4_500_000. * sum).round() as u64
}

fn assign(rows: &[Forecast], name: &str, budget: usize, ids: Option<&[u16]>) -> Result<[u8; 8]> {
    let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
    if ids.is_some() != (name == "ids") {
        return Err("identifier access".into());
    }
    let width = match name {
        "zero" => return Ok([0; 8]),
        "w2" => 2,
        "w4" => 4,
        "w8" => 8,
        "nominal" => {
            order.sort_by_key(|&i| rows[i].n);
            4
        }
        "equal" => {
            let keys = order.map(|i| {
                let f = &rows[i];
                (f.n, f.a.iter().zip(&f.b).filter(|(x, y)| x != y).count())
            });
            order.sort_by_key(|&i| keys[i]);
            4
        }
        "moment" | "eqsize" | "raw" | "ids" => {
            let sizes = order.map(|i| {
                let f = &rows[i];
                if let Some(counts) = ids {
                    let n = u64::from(f.n / 2);
                    (2 * n * 32 * n, 32 * n + u64::from(counts[i]))
                } else if name == "eqsize" {
                    equal_size(f)
                } else {
                    effective(f, name == "raw")
                }
            });
            order.sort_by(|&i, &j| (sizes[i].0 * sizes[j].1).cmp(&(sizes[j].0 * sizes[i].1)));
            4
        }
        "proxy" | "scaled" => {
            let points = order.map(|i| score(&rows[i], name == "scaled"));
            order.sort_by_key(|&i| Reverse(points[i]));
            4
        }
        _ => return Err("unknown schedule".into()),
    };
    let mut plan = [0; 8];
    for &i in &order[..budget / (2 * width)] {
        plan[i] = width as u8;
    }
    Ok(plan)
}

fn collect(out: &mut impl Write, job: &str, risks: &[Table]) -> Result<()> {
    let fields = job.split('\t').collect::<Vec<_>>();
    let &[panel, index, seed] = fields.as_slice() else {
        return Err("invalid job".into());
    };
    let index = index.parse::<usize>()?;
    let seed = seed.parse::<u64>()?;
    let blind = panel.starts_with("blind-");
    let mut rng = Rng::new(seed);
    let start = Instant::now();
    let mut views = (0..if blind { 4 } else { 1 })
        .map(|_| View {
            rows: Vec::with_capacity(8),
            ids: Vec::with_capacity(8),
        })
        .collect::<Vec<_>>();
    for _ in 0..8 {
        draw(&mut rng, &mut views)?;
    }
    let draw_ns = start.elapsed().as_nanos();
    let offsets: &[usize] = if blind {
        &[0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6]
    } else {
        &[0, 1, 3, 2]
    };
    let cells = 2 * views.len();
    let mut results = Vec::with_capacity(cells * offsets.len());
    for k in 0..cells {
        let cell = (index + index / 24 + k) % cells;
        let view = &views[cell / 2];
        let budget = 16 * (1 + cell % 2);
        for &j in offsets {
            let name = METHODS[(index + cell + j) % offsets.len()];
            let ids = (name == "ids").then_some(view.ids.as_slice());
            results.push((
                VIEWS[cell / 2],
                budget,
                name,
                decide(&view.rows, name, budget, risks, ids)?,
            ));
        }
    }
    writeln!(out, "P\t{panel}\t{index}\t{seed}\t{draw_ns}")?;
    // Recompute audit fields after timing. They do not supply another schedule's inputs.
    for (v, view) in views.iter().enumerate() {
        for (x, j) in view.rows.iter().zip(&view.ids) {
            let f = fit(x)?;
            write!(
                out,
                "R\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                VIEWS[v],
                x.n,
                x.seed,
                j,
                difference(&f),
                variation(&f),
                score(&f, false),
                score(&f, true)
            )?;
            for i in 0..32 {
                write!(out, "\t{},{},{}", x.a[i], x.b[i], x.paid[i])?;
            }
            writeln!(out)?;
        }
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
    write!(out, "T\t{}", start.elapsed().as_nanos())?;
    for x in risks.iter().flatten().flatten() {
        write!(out, "\t{x}")?;
    }
    writeln!(out)?;
    for line in io::stdin().lock().lines() {
        collect(&mut out, &line?, &risks)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn observed_only() -> Result<()> {
    let mut x = Observations {
        seed: 21,
        n: 4,
        a: [2; 32],
        b: [2; 32],
        paid: [0; 32],
    };
    let f = fit(&x)?;
    assert_eq!(difference(&f), 0);
    let (a, b) = effective(&f, false);
    assert_eq!(a * 7, 32 * b);
    x.a.fill(4);
    x.b.fill(0);
    assert_eq!(effective(&fit(&x)?, false), (8, 1));
    x.a.fill(3);
    let rows = (0..8).map(|_| fit(&x)).collect::<Result<Vec<_>>>()?;
    let (a, b) = effective(&rows[0], false);
    assert_eq!(a, 8 * b);
    assert!(assign(&rows, "moment", 16, Some(&[1; 8])).is_err());
    assert!(assign(&rows, "ids", 16, None).is_err());
    assert_eq!(
        assign(&rows, "ids", 16, Some(&[0, 2, 1, 0, 0, 0, 0, 0]))?,
        [0, 4, 4, 0, 0, 0, 0, 0]
    );
    Ok(())
}

#[test]
fn pair_budget_and_payment() -> Result<()> {
    let mut v = [View {
        rows: Vec::new(),
        ids: Vec::new(),
    }];
    let mut rng = Rng::new(77);
    for _ in 0..8 {
        draw(&mut rng, &mut v)?;
    }
    let x = &v[0].rows;
    let risks = LEVELS.map(|n| table(usize::from(n) + 16));
    for n in LEVELS {
        assert_eq!(SCALE % (i32::from(n) + 18), 0);
    }
    for name in METHODS {
        for b in [16, 32] {
            let ids = (name == "ids").then_some(v[0].ids.as_slice());
            let r = decide(x, name, b, &risks, ids)?;
            let visits = r.cells.iter().map(|c| usize::from(c[3])).sum::<usize>();
            assert_eq!(visits, if name == "zero" { 0 } else { b });
            assert!(r.cells.iter().all(|c| c[4] == 1 && c[5] == c[3]));
        }
    }
    Ok(())
}
