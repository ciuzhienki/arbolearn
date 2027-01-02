//! Measure one complete decision per price map with a shared compiled geometry.

#[allow(dead_code, unused_imports)]
mod rng;
mod solver;

use rng::Rng;
use solver::{Cache, Device, Policy, decide};
use std::{
    hint::black_box,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Point = i128;
type Prices = [u16; 256];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REPEATS: usize = 32;

struct Plan {
    available: &'static [u64],
    order: &'static [(usize, usize)],
    gates: &'static [(usize, usize)],
    spans: &'static [(usize, usize)],
    arcs: &'static [(usize, Point, usize, usize)],
    codes: &'static [u64],
    prefix: &'static [u64],
    watch: &'static [u32],
    up: &'static [u32],
}
include!("tables.rs");

struct Tape(Prices);
impl Device for Tape {
    #[inline(never)]
    fn ask(&self, k: usize) -> u16 {
        self.0[k]
    }
}

fn draw(plan: &Plan, seed: u64, law: &str) -> Result<Tape> {
    let mut rng = Rng::new(seed);
    let levels = [(); 8].map(|_| rng.index(10_001).unwrap());
    let mut fees = [0; 256];
    for &(edge, group) in plan.gates {
        let flag = rng.index(5) == Some(0);
        let individual = rng.index(10_001).unwrap();
        let shared = |i: usize| (85 * levels[i] + 15 * individual + 50) / 100;
        let price = match law {
            "shared" => shared(group),
            "mixed" => shared(group ^ usize::from(flag)),
            "independent" => individual,
            _ => return Err("unknown law".into()),
        };
        fees[edge] = price as u16;
    }
    Ok(Tape(fees))
}

fn collect(out: &mut impl Write, caches: &[Cache; 2], line: &str) -> Result<()> {
    let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
    let &[_, layout, law, _, seed, prefix, limited, order] = fields.as_slice() else {
        return Err("invalid job".into());
    };
    let (plan, cache) = match layout {
        "lake" => (&LAKE, &caches[0]),
        "hole" => (&HOLE, &caches[1]),
        _ => return Err("unknown layout".into()),
    };
    let methods = [
        Policy::Static,
        Policy::Once(prefix.parse()?),
        Policy::Blocks,
        Policy::Whole,
        Policy::First,
        Policy::Rebuild,
        Policy::Bounded,
        Policy::Limited(limited.parse()?),
    ];
    let start = Instant::now();
    let tape = draw(plan, seed.parse()?, law)?;
    writeln!(out, "G\t{line}\t{}", start.elapsed().as_nanos())?;
    for index in order.bytes() {
        let arm = (index - b'0') as usize;
        let method = methods[arm];
        let trial = Instant::now();
        let sample = decide(cache, &tape, method);
        let ns = if order == "0" {
            trial.elapsed().as_nanos()
        } else {
            let clock = Instant::now();
            for _ in 0..REPEATS {
                black_box(decide(
                    black_box(cache),
                    black_box(&tape),
                    black_box(method),
                ));
            }
            clock.elapsed().as_nanos()
        };
        write!(
            out,
            "D\t{arm}\t{}\t{}\t{}\t{}\t{}\t{}\t{ns}",
            sample.path, sample.lower, sample.upper, sample.fees, sample.waves, sample.updates
        )?;
        for mask in &sample.batches[..sample.rounds] {
            write!(out, "\t{mask:x}")?;
        }
        writeln!(out)?;
    }
    write!(out, "T")?;
    for &(k, _) in plan.order {
        write!(out, "\t{}", tape.0[k])?;
    }
    writeln!(out)?;
    Ok(())
}

fn main() -> Result<()> {
    let mut output = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let caches = [Cache::new(&LAKE), Cache::new(&HOLE)];
    writeln!(output, "P\t{}", start.elapsed().as_nanos())?;
    for line in io::stdin().lock().lines() {
        collect(&mut output, &caches, &line?)?;
    }
    output.flush()?;
    Ok(())
}

#[test]
fn exact_quotes_and_intervals() -> Result<()> {
    for plan in [&LAKE, &HOLE] {
        let cache = Cache::new(plan);
        for price in [0, 10_000, 521] {
            let mut tape = Tape([0; 256]);
            for &(k, _) in plan.gates {
                tape.0[k] = price;
            }
            let reference = decide(&cache, &tape, Policy::Static);
            let whole = decide(&cache, &tape, Policy::Whole);
            let rebuilt = decide(&cache, &tape, Policy::Rebuild);
            assert_eq!(whole.path, rebuilt.path);
            assert_eq!(whole.batches, rebuilt.batches);
            for method in [
                Policy::Whole,
                Policy::First,
                Policy::Blocks,
                Policy::Once(15),
                Policy::Rebuild,
            ] {
                let test = decide(&cache, &tape, method);
                assert_eq!(test.upper, reference.lower);
                assert_eq!(test.upper, test.lower);
            }
            for method in [Policy::Bounded, Policy::Limited(15)] {
                let test = decide(&cache, &tape, method);
                assert!(test.lower <= reference.upper && test.upper >= reference.lower);
                assert!(test.upper - test.lower <= solver::TOLERANCE);
            }
        }
    }
    Ok(())
}
