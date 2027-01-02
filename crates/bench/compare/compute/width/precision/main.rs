//! Place budgeted contract searches using only current forecast samples.

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        mdp::{Branch, Mdp},
        planning::{FiniteModel, Measured, Model},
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
const SCALE: i32 = 121_550;
const LEVELS: [u8; 4] = [2, 4, 8, 16];
const METHODS: [&str; 12] = [
    "zero", "w2", "w4", "w8", "low2", "low4", "score", "full", "count", "random", "save", "shift",
];
include!(env!("PRECISION_PLANNER"));

struct Offer {
    risk: u16,
    gain: i32,
}
struct Forecast {
    n: u8,
    count: [u8; 32],
}
struct Input {
    seed: u64,
    q: [u8; 32],
    model: FiniteModel,
}
struct Choice {
    fallback: usize,
    candidate: usize,
    played: usize,
    visits: u64,
    initial: usize,
    recurrent: usize,
    base: u8,
    best: u8,
    hits: Vec<u8>,
}

fn draw(rng: &mut Rng, blind: bool) -> Result<(Forecast, Input, u128)> {
    let level = 2 * usize::from(rng.next_u64() & 1 != 0) + usize::from(!blind);
    let n = LEVELS[level];
    let p: [f64; 32] = std::array::from_fn(|_| rng.open01());
    let mut trials = Rng::new(rng.next_u64());
    let seed = rng.next_u64();
    let start = Instant::now();
    let mut sample = |k| p.map(|x| (0..k).filter(|_| trials.open01() < x).count() as u8);
    let q = sample(n);
    let r = sample(n);
    let paid = sample(16);
    let count = std::array::from_fn(|i| q[i] + r[i]);
    let mut values = vec![9. * f64::from(*q.iter().max().ok_or("empty forecast")?) / f64::from(n)];
    values.extend(q.map(|x| 10. * f64::from(x) / f64::from(n)));
    let mut priors = vec![vec![0.; 32]; 33];
    priors[0] = standardize(&count.map(f64::from))
        .into_iter()
        .map(f64::exp)
        .collect();
    for row in &mut priors[1..] {
        row[0] = 1.;
    }
    let mdp = contracts(&paid.map(|x| f64::from(x) / 16.))?;
    let model = FiniteModel::with_policy(&mdp, 0.9, &values, &priors)?;
    Ok((
        Forecast { n, count },
        Input { seed, q, model },
        start.elapsed().as_nanos(),
    ))
}

fn score(forecast: &Forecast) -> u64 {
    let mut values = forecast.count;
    values.sort_unstable_by(|x, y| y.cmp(x));
    let m = 2. * f64::from(forecast.n);
    let stats = |hits| {
        let p = (f64::from(hits) + 1.) / (m + 2.);
        (p, 16. * p * (1. - p) / ((m + 3.) * (m + 18.)))
    };
    let (top, var) = stats(values[0]);
    let bound = values[1..4]
        .iter()
        .map(|&x| {
            let (p, v) = stats(x);
            let d = top - p;
            (d * d + var + v).sqrt() - d
        })
        .sum::<f64>();
    (4_500_000. * bound).round() as u64
}

fn assign(rows: &[Forecast], name: &str, seed: u64, target: u64) -> Result<[u8; 8]> {
    let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
    let (count, width) = match name {
        "zero" => (0, 0),
        "w2" => (8, 2),
        "w4" => (4, 4),
        "w8" => (2, 8),
        "full" => (8, 4),
        "low2" => (4, 2),
        "low4" => (2, 4),
        "count" => {
            order.sort_by_key(|&i| rows[i].n);
            (4, 4)
        }
        "random" => {
            Rng::new(seed ^ 0x9e3779b97f4a7c15).shuffle(&mut order);
            (4, 4)
        }
        "score" | "save" | "shift" => {
            let points = order.map(|i| score(&rows[i]));
            order.sort_by_key(|&i| Reverse(points[i]));
            let mut k = 4;
            if name != "score" {
                let goal = target * order[..4].iter().map(|&i| points[i]).sum::<u64>();
                let mut used = 0;
                k = 0;
                while k < 4 && used < goal {
                    used += 100 * points[order[k]];
                    k += 1;
                }
            }
            (k, 4)
        }
        _ => return Err("unknown placement".into()),
    };
    let mut plan = [0; 8];
    for &i in &order[..count] {
        plan[i] = width;
    }
    if name == "shift" {
        plan.rotate_left(1);
    }
    Ok(plan)
}

fn play(x: &Input, f: &Forecast, width: u8) -> Result<Choice> {
    let mut model = Measured::new(&x.model);
    let obs = Discrete::new(0, (0..32).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let Prediction::Decision {
        handle,
        player,
        value,
        actions,
        priors,
    } = roots.pop().ok_or("missing prediction")?
    else {
        return Err("invalid root".into());
    };
    let mut offers = actions.into_iter().zip(priors).collect::<Vec<_>>();
    offers.sort_by_key(|&(i, _)| (Reverse(f.count[i]), i));
    let peak = f.count[offers.first().ok_or("no offers")?.0];
    let len = offers.iter().take_while(|x| f.count[x.0] == peak).count();
    let slot = Rng::new(x.seed).index(len).ok_or("empty tie")?;
    offers[..=slot].rotate_right(1);
    let fallback = offers[0].0;
    let mut candidate = fallback;
    let mut visits = 0;
    let mut hits = Vec::with_capacity(width.into());
    let mut best = peak;
    let cfg = Config {
        seed: x.seed,
        interior: Interior::Puct {
            c: 0.4,
            fpu: 0.2,
            loss: None,
        },
        ..Config::default()
    };
    for pair in offers[..usize::from(width)].as_chunks::<2>().0 {
        let root = Prediction::Decision {
            handle,
            player,
            value,
            actions: pair.iter().map(|e| e.0).collect(),
            priors: pair.iter().map(|e| e.1).collect(),
        };
        let mut tree = ModelSearch::new(&root, cfg)?;
        tree.begin(Spec {
            noise: Noise::Zero,
            root: RootPolicy::Halving { candidates: 2 },
            ..Spec::halving(4)
        })?;
        model::single(&mut tree, &mut model, 1, || false)?;
        let result = tree.outcome();
        visits += result.visits().1;
        for &(i, _) in pair {
            let edge = result
                .root_node()
                .edges()
                .find(|v| v.action == i)
                .ok_or("missing offer")?;
            let q = 9. * f64::from(x.q[i]) / f64::from(f.n);
            let h = (edge.value().ok_or("missing value")? - 0.95 * q) * 320. / 9.;
            if edge.visits != 2
                || !(0.0..=16.0).contains(&h.round())
                || (h - h.round()).abs() > 1e-7
            {
                return Err("invalid payment evidence".into());
            }
            let observed = h.round() as u8;
            hits.push(observed);
            if f.count[i] + observed > best {
                best = f.count[i] + observed;
                candidate = i;
            }
        }
    }
    let calls = model.counts();
    Ok(Choice {
        fallback,
        candidate,
        played: fallback,
        visits,
        initial: calls.initial_rows,
        recurrent: calls.recurrent_rows,
        base: peak + hits.first().copied().unwrap_or(0),
        best,
        hits,
    })
}
type Table = Vec<Vec<u16>>;

fn table(n: usize) -> Table {
    let mut p = vec![vec![0.; n + 1]; n + 1];
    // The density times the survival function has degree 2n + 1 on the integration interval.
    for j in 0..49 {
        let mut z = (std::f64::consts::PI * (j as f64 + 0.75) / 49.5).cos();
        let mut d = 0.;
        for _ in 0..12 {
            let (mut a, mut b) = (1., z);
            for k in 2..=49 {
                let u = k as f64;
                (a, b) = (b, ((2. * u - 1.) * z * b - (u - 1.) * a) / u);
            }
            d = 49. * (a - z * b) / (1. - z * z);
            z -= b / d;
        }
        let x = (1. + z) * 17. / 36.;
        let w = (17. / 18.) / ((1. - z * z) * d * d);
        let density = (0..=n)
            .map(|i| (n + 1) as f64 * w * mass(n, i, x))
            .collect::<Vec<_>>();
        let mut survival = 0.;
        for (k, row) in p.iter_mut().enumerate() {
            survival += mass(n + 1, k, x + 1. / 18.);
            for (value, q) in row.iter_mut().zip(&density) {
                *value += survival * q;
            }
        }
    }
    p.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|x| (10_000. * x).ceil().min(10_000.) as u16)
                .collect()
        })
        .collect()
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
            let gain = i32::from(c.best - c.base) * (SCALE / (2 * i32::from(f.n) + 18));
            let risk =
                tables[f.n.trailing_zeros() as usize - 1][usize::from(c.base)][usize::from(c.best)];
            Offer { gain, risk }
        })
        .collect::<Vec<_>>();
    let mask = optimize(&items, positive);
    for (i, c) in moves.iter_mut().enumerate() {
        if mask >> i & 1 != 0 {
            c.played = c.candidate
        }
    }
    mask
}

fn collect(out: &mut impl Write, job: &str, tables: &[Table]) -> Result<()> {
    let columns = job.split('\t').collect::<Vec<_>>();
    let &[panel, index, seed, target] = columns.as_slice() else {
        return Err("invalid job".into());
    };
    let (index, seed, target) = (
        index.parse::<usize>()?,
        seed.parse::<u64>()?,
        target.parse::<u64>()?,
    );
    let blind = panel.starts_with("blind-");
    let mut rng = Rng::new(seed);
    let (mut fit, mut samples) = (0, 0);
    let mut rows = Vec::new();
    let mut inputs = Vec::new();
    for _ in 0..8 {
        let (f, m, ns) = draw(&mut rng, blind)?;
        fit += ns;
        samples += 32 * (16 + 2 * usize::from(f.n));
        rows.push(f);
        inputs.push(m);
    }
    let count = if blind { 12 } else { 8 };
    let mut batches = Vec::new();
    for step in 0..count {
        let offset = if step % 2 == 0 {
            count - step / 2
        } else {
            1 + step / 2
        };
        let name = METHODS[(offset + index) % count];
        let start = Instant::now();
        let allocation = assign(&rows, name, seed, target)?;
        let schedule = start.elapsed().as_nanos();
        let mut moves = inputs
            .iter()
            .zip(&rows)
            .zip(allocation)
            .map(|((x, f), k)| play(x, f, k))
            .collect::<Result<Vec<_>>>()?;
        let guard_start = Instant::now();
        let mask = if name == "zero" {
            0
        } else {
            protect(&rows, &mut moves, tables)
        };
        let guard = if name == "zero" {
            0
        } else {
            guard_start.elapsed().as_nanos()
        };
        batches.push((
            name,
            start.elapsed().as_nanos(),
            schedule,
            guard,
            mask,
            moves,
        ));
    }
    writeln!(out, "P\t{panel}\t{index}\t{seed}\t{fit}\t{samples}")?;
    for (f, x) in rows.iter().zip(&inputs) {
        write!(out, "R\t{}\t{}\t{}", f.n, x.seed, score(f))?;
        let payments = x
            .model
            .nodes()
            .iter()
            .skip(1)
            .map(|v| {
                v.edges
                    .first()
                    .map(|edge| (16. * edge.reward).round() as u8)
                    .ok_or("payment")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for values in [&f.count[..], &x.q, &payments] {
            for (j, v) in values.iter().enumerate() {
                write!(out, "{}{v}", if j == 0 { '\t' } else { ',' })?;
            }
        }
        writeln!(out)?;
    }
    for (name, time, schedule, guard, mask, moves) in batches {
        write!(out, "D\t{name}\t{time}\t{schedule}\t{guard}\t{mask}")?;
        for c in moves {
            write!(
                out,
                "\t{},{},{},{},{},{}",
                c.fallback, c.candidate, c.played, c.visits, c.initial, c.recurrent
            )?;
            for v in c.hits {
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
    let tables = LEVELS.map(|n| table(2 * usize::from(n) + 16));
    write!(out, "T\t{}", start.elapsed().as_nanos())?;
    for x in tables.iter().flatten().flatten() {
        write!(out, "\t{x}")?;
    }
    writeln!(out)?;
    for line in io::stdin().lock().lines() {
        collect(&mut out, &line?, &tables)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn count_ties_and_empty_prefix() -> Result<()> {
    let rows = LEVELS
        .iter()
        .cycle()
        .take(8)
        .map(|&n| Forecast {
            n,
            count: [n * 2; 32],
        })
        .collect::<Vec<_>>();
    assert!(score(&rows[0]) > score(&rows[1]));
    assert_eq!(assign(&rows, "count", 0, 0)?, [4, 4, 0, 0, 4, 4, 0, 0]);
    assert_eq!(assign(&rows, "score", 0, 0)?, assign(&rows, "count", 0, 0)?);
    assert_eq!(assign(&rows, "save", 0, 0)?, [0; 8]);
    assert_eq!(assign(&rows, "shift", 0, 100)?, [4, 0, 0, 4, 4, 0, 0, 4]);
    for n in LEVELS {
        assert_eq!(SCALE % (2 * i32::from(n) + 18), 0);
    }
    assert_eq!(table(48)[45][48], 32);
    Ok(())
}

#[test]
fn fallback_first_even_outside_natural_order() -> Result<()> {
    let (mut f, x, _) = draw(&mut Rng::new(33), true)?;
    f.count.fill(2 * f.n);
    let a = play(&x, &f, 0)?;
    let b = play(&x, &f, 2)?;
    assert_eq!(a.fallback, b.fallback);
    assert_eq!(b.hits.len(), 2);
    assert_eq!((b.initial, b.recurrent, b.visits), (1, 4, 4));
    Ok(())
}
