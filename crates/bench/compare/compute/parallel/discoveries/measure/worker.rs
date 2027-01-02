//! All timed paths deliver four scored actions with replacement.

mod draw;
#[path = "../../endpoints/measure/input.rs"]
pub mod input;
#[path = "../../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;
mod work;

use arbolearn::rng::Rng;
use input::{Inputs, Row};
use std::{collections::BTreeMap, env, hint::black_box, path::Path, time::Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Mode {
    Shared,
    Reuse,
    Endpoint,
    Literal,
    All,
    Ordinary,
    Cache,
    Mask,
    Direct,
    Full,
    DirectCache,
    Immediate,
}

#[derive(Clone, Copy)]
struct Input<'a> {
    s: usize,
    data: &'a Inputs,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Draw {
    i: usize,
    m: u64,
    q: f64,
}

type Answer = [Draw; 4];

impl<'a> Input<'a> {
    fn row(self) -> &'a Row {
        &self.data.rows[self.s]
    }

    fn reply(self, i: usize, q: f64) -> Draw {
        Draw {
            i,
            q,
            m: self.data.multiplier(self.s, i, q),
        }
    }

    fn score(self, i: usize) -> Draw {
        self.reply(i, self.data.score(self.s, i))
    }
}

fn cases() -> Vec<(Mode, usize)> {
    use Mode::*;
    let mut cases = Vec::new();
    for batch in [1, 32] {
        for mode in [Shared, Reuse, Endpoint, Literal, All, Ordinary, Cache] {
            cases.push((mode, batch));
        }
    }
    for mode in [Mask, Direct, Full, DirectCache, Immediate] {
        cases.push((mode, 1));
    }
    cases
}

fn group(mode: Mode) -> Mode {
    match mode {
        Mode::Mask | Mode::Reuse | Mode::Direct => Mode::Shared,
        Mode::Ordinary | Mode::Full | Mode::Cache | Mode::DirectCache => Mode::All,
        _ => mode,
    }
}

fn check(
    data: &Inputs,
    mode: Mode,
    batch: usize,
    repeats: usize,
    out: &work::Results,
) -> (u64, f64) {
    let n = data.rows.len();
    let count = n * repeats;
    assert_eq!(out.draws.len(), count);
    let cached = matches!(mode, Mode::Cache | Mode::DirectCache);
    let rows = if cached { n } else { count };
    let batches = n.div_ceil(batch) * (rows / n);
    let calls = out.calls;
    if matches!(
        mode,
        Mode::Direct | Mode::Full | Mode::DirectCache | Mode::Immediate
    ) {
        assert_eq!(calls, Default::default());
    } else {
        assert_eq!(calls.initial_rows, rows);
        assert_eq!(calls.recurrent_rows, out.paid);
        assert_eq!(calls.initial_batches, batches);
        assert_eq!(calls.recurrent_batches, batches);
    }
    assert_eq!(
        out.waves,
        if mode == Mode::Immediate {
            out.paid
        } else {
            batches
        }
    );
    let mut signature = 0_u64;
    let mut gain = 0.;
    for (j, ans) in out.draws.iter().enumerate() {
        let r = &data.rows[j % n];
        for &Draw { i, m, q } in ans {
            assert_eq!(r.multipliers[i], m);
            assert_eq!(r.scores[i].to_bits(), q.to_bits());
            signature = signature
                .rotate_left(7)
                .wrapping_add(i as u64 ^ m.rotate_left(13) ^ q.to_bits());
            gain += q - r.mean;
        }
    }
    (signature, gain)
}

fn compare(data: &Inputs, repeats: usize, seed: u64, clock: u64) {
    let mut schedule = Rng::new(clock);
    let mut rows = BTreeMap::new();
    let mut answers = BTreeMap::new();
    for round in 0..3 {
        let mut order = cases();
        schedule.shuffle(&mut order);
        for direction in 0..2 {
            for &(mode, batch) in &order {
                let now = Instant::now();
                let out = black_box(work::run(data, mode, batch, repeats, seed));
                let ns = now.elapsed().as_nanos();
                let (signature, gain) = check(data, mode, batch, repeats, &out);
                let old = answers
                    .entry(group(mode))
                    .or_insert_with(|| out.draws.clone());
                assert_eq!(&out.draws, old);
                let calls = out.calls;
                let receipt = format!(
                    "{} {} {} {} {} {} {signature:016x} {gain:.17e}",
                    out.paid,
                    out.waves,
                    calls.initial_batches,
                    calls.initial_rows,
                    calls.recurrent_batches,
                    calls.recurrent_rows
                );
                let expected = rows.entry((mode, batch)).or_insert_with(|| receipt.clone());
                assert_eq!(&receipt, expected);
                if round != 0 {
                    println!("ROW {round} {direction} {mode:?} {batch} {ns} {receipt}");
                }
            }
            order.reverse();
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let path = Path::new(&args[0]);
    let data = match args[1].as_str() {
        "stations" => Inputs::stations(path, args[2].parse().unwrap(), 64, true),
        "boards" => Inputs::boards(path),
        _ => panic!(),
    };
    let n = data.rows.len();
    let mut distinct = 0.;
    let mut any = 0.;
    let mut full = 0;
    for row in &data.rows {
        assert!(row.root.actions.iter().copied().eq(0..row.prior.len()));
        full += row.prior.len();
        let total: u64 = row.prior.iter().sum();
        let hit = |b| {
            let miss = (total - b) as f64 * input::LOW as f64;
            1.0 - (miss / (miss + b as f64 * input::HIGH as f64)).powi(4)
        };
        distinct += row.prior.iter().map(|&b| hit(b)).sum::<f64>();
        any += row
            .prior
            .chunks(8)
            .map(|x| hit(x.iter().sum::<u64>()))
            .sum::<f64>();
    }
    println!("MENU {n} {full} {distinct:.17e} {any:.17e}");
    compare(&data, 4, args[3].parse().unwrap(), args[4].parse().unwrap());
}
