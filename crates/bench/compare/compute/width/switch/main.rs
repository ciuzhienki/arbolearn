//! Measure changes to a seeded fallback after a paid search.

#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use std::{
    io::{self, BufRead, BufWriter, Write},
    rc::Rc,
    time::Instant,
};
use tasks::{Input, Pool};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const POOL: usize = 8;

include!(env!("SWITCH_PLANNER"));

const RULES: [&str; 7] = [
    "positive", "equal", "cap", "price", "greedy", "shared", "random",
];
const FULL: u128 = 10_000_u128.pow(8);
const LIMIT: u128 = FULL / 100 * 95;
type Table = [[u16; 49]; 82];

fn mass(n: usize, j: usize, p: f64) -> f64 {
    let c = (1..=j).fold(1., |x, i| x * (n + 1 - i) as f64 / i as f64);
    c * p.powi(j as i32) * (1. - p).powi((n - j) as i32)
}

fn table() -> Table {
    // Integrate a polynomial of degree at most 97 with 49 Gauss-Legendre nodes.
    let mut probs = [[0.; 49]; 82];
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
        let density: [f64; 49] = std::array::from_fn(|k| 49. * w * mass(48, k, x));
        for (n, offset) in [(32, 0), (48, 33)] {
            let mut survival = 0.;
            for k in 0..=n {
                survival += mass(n + 1, k, x + 1. / 18.);
                for (v, &f) in probs[offset + k].iter_mut().zip(&density) {
                    *v += survival * f;
                }
            }
        }
    }
    probs.map(|row| row.map(|p| (10_000. * p).ceil().min(10_000.) as u16))
}

#[derive(Clone, Copy, Debug, Default)]
struct Offer {
    fallback: usize,
    gain: i32,
    risk: u16,
}

fn evaluate(q: &[f64], r: &[f64], seed: u64, paid: &Decision, table: &Table) -> Result<Offer> {
    let mut order = q
        .iter()
        .zip(r)
        .enumerate()
        .map(|(i, (&a, &b))| Ok((i, count(a)? + count(b)?)))
        .collect::<Result<Vec<_>>>()?;
    order.sort_by_key(|x| std::cmp::Reverse(x.1));
    let top = order.first().ok_or("empty menu")?.1;
    let tied = order.iter().take_while(|x| x.1 == top).count();
    let slot = Rng::new(seed).index(tied).ok_or("empty tie")?;
    let fallback = order[slot].0;
    if fallback == paid.action {
        return Ok(Offer {
            fallback,
            ..Offer::default()
        });
    }
    let score = order
        .iter()
        .zip(&paid.hits)
        .find(|((i, _), _)| *i == paid.action)
        .map(|((_, x), h)| x + h)
        .ok_or("proposal outside search")?;
    let (offset, weight, t) = if let Some(hit) = paid.hits.get(slot) {
        (33, 17, top + hit)
    } else {
        (0, 25, top)
    };
    Ok(Offer {
        fallback,
        gain: 17 * (1 + i32::from(score)) - weight * (1 + i32::from(t)),
        risk: table[offset + usize::from(t)][usize::from(score)],
    })
}

fn optimize(items: &[Offer], positive: u8) -> u8 {
    let mut best = (0, FULL, std::cmp::Reverse(0));
    let mut mask = positive;
    while mask != 0 {
        let mut value = 0;
        let mut safe = 1_u128;
        for (i, x) in items.iter().enumerate() {
            safe *= if mask >> i & 1 == 1 {
                value += x.gain;
                u128::from(10_000 - x.risk)
            } else {
                10_000
            };
        }
        if safe >= LIMIT {
            best = best.max((value, safe, std::cmp::Reverse(mask)));
        }
        mask = (mask - 1) & positive;
    }
    best.2.0
}

fn decide(rule: &str, items: &[Offer], seed: u64, cap: u16, price: i64) -> Result<u8> {
    let mut selected = 0_u8;
    for (i, x) in items.iter().enumerate() {
        if x.gain > 0
            && match rule {
                "cap" => x.risk <= cap,
                "equal" => x.risk <= 63,
                "price" => 90_000 * i64::from(x.gain) >= 850 * price * i64::from(x.risk),
                _ => true,
            }
        {
            selected |= 1 << i;
        }
    }
    if matches!(rule, "greedy" | "random") {
        let mut order = (0..items.len())
            .filter(|&i| selected >> i & 1 != 0)
            .collect::<Vec<_>>();
        if rule == "random" {
            let n = optimize(items, selected).count_ones() as usize;
            Rng::new(seed ^ 0x94d049bb133111eb).shuffle(&mut order);
            return Ok(order.iter().take(n).fold(0, |mask, &i| mask | (1 << i)));
        }
        order.sort_by_key(|&i| (items[i].risk, -items[i].gain));
        let mut safe = FULL;
        let mut accepted = 0;
        for i in order {
            // Each of the eight offers replaces one untouched factor of 10,000.
            debug_assert_eq!(safe % 10_000, 0);
            safe = safe / 10_000 * u128::from(10_000 - items[i].risk);
            if safe < LIMIT {
                break;
            }
            accepted |= 1 << i;
        }
        return Ok(accepted);
    }
    match rule {
        "shared" => Ok(optimize(items, selected)),
        "positive" | "cap" | "equal" | "price" => Ok(selected),
        _ => Err("unknown rule".into()),
    }
}

fn collect(out: &mut impl Write, job: &str, table: &Table) -> Result<()> {
    let fields = job.split('\t').collect::<Vec<_>>();
    let &[panel, index, seed, cap, price] = fields.as_slice() else {
        return Err("invalid job".into());
    };
    let (index, seed, cap, price) = (
        index.parse::<usize>()?,
        seed.parse()?,
        cap.parse()?,
        price.parse()?,
    );
    let pool = Pool::draw("contracts", seed)?;
    let mut batches = Vec::new();
    let mut order = [("zero", 0), ("w8", 8)];
    order.rotate_left(index % 2);
    for (name, width) in order {
        let start = Instant::now();
        let decisions = pool
            .inputs
            .iter()
            .map(|x| play(x, width, name))
            .collect::<Result<Vec<_>>>()?;
        batches.push((name, start.elapsed().as_nanos(), 0, decisions));
    }
    let paid = &batches[1 - index % 2].3;
    let start = Instant::now();
    let items = pool
        .inputs
        .iter()
        .zip(paid)
        .map(|(x, d)| evaluate(&x.q, &x.r, x.seed, d, table))
        .collect::<Result<Vec<_>>>()?;
    let common = start.elapsed().as_nanos();
    if items.len() != POOL
        || items
            .iter()
            .zip(&batches[index % 2].3)
            .any(|(x, d)| x.fallback != d.action)
    {
        return Err("fallback mismatch".into());
    }
    let mut rules = RULES;
    rules.rotate_left(index % RULES.len());
    let mut masks = Vec::new();
    for rule in rules {
        let start = Instant::now();
        let mask = decide(rule, &items, seed, cap, price)?;
        masks.push((rule, mask, start.elapsed().as_nanos()));
    }
    writeln!(
        out,
        "P\t{panel}\t{index}\t{seed}\t{}\t{}\t{common}",
        pool.fit_ns, pool.observations
    )?;
    for input in &pool.inputs {
        if Rc::ptr_eq(&input.model, &input.blended) {
            return Err("missing mean prior".into());
        }
        write!(out, "R\t{}", input.seed)?;
        for row in [&input.q, &input.r] {
            for (i, value) in row.iter().enumerate() {
                write!(out, "{}{value}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let (root, offers) = input.blended.nodes().split_first().ok_or("missing root")?;
        write!(out, "\t{}\t", root.value)?;
        for (i, offer) in offers.iter().enumerate() {
            let hits = 16. * offer.edges.first().ok_or("missing payment")?.reward;
            write!(out, "{}{hits}", if i == 0 { "" } else { "," })?;
        }
        writeln!(out)?;
    }
    for (name, ns, assignment, decisions) in batches {
        write!(
            out,
            "D\t{name}\t{ns}\t{assignment}\t{}",
            decisions.iter().map(|d| d.readout_ns).sum::<u128>()
        )?;
        for d in decisions {
            write!(
                out,
                "\t{},{},{},{},{}",
                d.action, d.visits, d.initial, d.recurrent, d.head
            )?;
            for x in d.hits {
                write!(out, ",{x}")?;
            }
        }
        writeln!(out)?;
    }

    write!(out, "E")?;
    for item in items {
        write!(out, "\t{},{},{}", item.fallback, item.gain, item.risk)?;
    }
    writeln!(out)?;
    for (name, mask, ns) in masks {
        writeln!(out, "M\t{name}\t{mask}\t{ns}")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let t = table();
    write!(out, "T\t{}", start.elapsed().as_nanos())?;
    for val in t.iter().flatten() {
        write!(out, "\t{val}")?;
    }
    writeln!(out)?;
    for line in io::stdin().lock().lines() {
        collect(&mut out, &line?, &t)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn unseen_fallback_uses_only_initial_evidence() -> Result<()> {
    let t = table();
    assert_eq!(t[33 + 45][48], 32);
    assert_eq!(t[33 + 48][48], 296);
    let paid = Decision {
        action: 0,
        head: 0,
        visits: 16,
        initial: 1,
        recurrent: 16,
        hits: vec![16; 8],
        readout_ns: 0,
    };
    let mut outside = false;
    for seed in 0..32 {
        let e = evaluate(&[9.; 32], &[9.; 32], seed, &paid, &t)?;
        if e.fallback >= 8 {
            outside = true;
            assert_eq!((e.gain, e.risk), (8, t[32][48]));
        } else if e.fallback != 0 {
            assert_eq!((e.gain, e.risk), (0, 296));
        } else {
            assert_eq!((e.gain, e.risk), (0, 0));
        }
    }
    assert!(outside);
    Ok(())
}

#[test]
fn strict_budget_discrete_ties_and_price_boundary() -> Result<()> {
    for (last, expected) in [(281, 255), (282, 127)] {
        let risks = [1, 3, 17, 31, 43, 59, 73, last];
        let items = risks.map(|risk| Offer {
            fallback: 0,
            gain: 1,
            risk,
        });
        assert_eq!(decide("greedy", &items, 1, 0, 4)?, expected);
        assert_eq!(decide("shared", &items, 1, 0, 4)?, expected);
    }
    let mut items = [Offer::default(); 8];
    items[0] = Offer {
        fallback: 0,
        gain: 17,
        risk: 450,
    };
    items[1] = items[0];
    assert_eq!(decide("price", &items, 1, 0, 4)?, 3);
    assert_eq!(decide("price", &items, 1, 0, 5)?, 0);
    assert_eq!(decide("shared", &items, 1, 0, 4)?, 1);
    items[1].risk = 499;
    items[1].gain = 34;
    assert_eq!(decide("shared", &items, 1, 0, 4)?, 2);
    assert_eq!(decide("greedy", &items, 1, 0, 4)?, 1);
    items[0].risk = 500;
    items[1].risk = 501;
    assert_eq!(decide("shared", &items, 1, 0, 4)?, 1);
    Ok(())
}
