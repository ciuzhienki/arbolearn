//! One workload per process. Timings include allocation and disposal of
//! every live stream. Each merge also builds and drops a four-return shard.
//! One block contains REPEATS batches of STREAMS * UPDATES operations.
//! visits and snapshots are counts per batch. VmHWM includes validation.
use arbolearn::{
    rng::Rng,
    root::{Branch, BranchSamples, Error},
};
use std::{hint::black_box, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "branch_streams observe|counted|merge final|each fixed|signed|range|extreme STREAMS UPDATES REPEATS [BLOCKS]";
const LANES: usize = 16;

#[derive(Clone, Copy)]
enum Update {
    Observe(f64),
    Counted(f64, u64),
    Merge([f64; 4]),
}

impl Update {
    fn apply(self, dst: &mut BranchSamples) -> std::result::Result<(), Error> {
        match self {
            Self::Observe(x) => dst.observe(x),
            Self::Counted(x, n) => dst.observe_n(x, n),
            Self::Merge(xs) => {
                let mut shard = BranchSamples::new();
                for x in xs {
                    shard.observe(x)?;
                }
                dst.merge(&shard)
            }
        }
    }
}

// Cycle the same small bank across lanes and time. Input generation and
// the independent slice oracle are outside the timed region.
fn tapes(mode: &str, case: &str, updates: usize) -> Vec<[Update; LANES]> {
    let mut rng = Rng::new(0x5354_524d);
    (0..updates.min(64))
        .map(|t| {
            std::array::from_fn(|lane| {
                let base = 0.1 + lane as f64 / 16.;
                let big = 2_f64.powi(54 + 17 * lane as i32);
                let mut draw = |i: usize| match case {
                    "fixed" => base,
                    "signed" => 2. * rng.open01() - 1.,
                    "range" => match i % 8 {
                        0 => big,
                        1 | 6 => base,
                        2 => base / big,
                        3 => -big,
                        5 => -base / big,
                        _ => -base,
                    },
                    _ => match i % 8 {
                        0 | 1 => f64::MAX,
                        2 | 3 => -f64::MAX,
                        4 => f64::from_bits(1),
                        5 => -f64::from_bits(1),
                        6 => base,
                        _ => -base,
                    },
                };
                match mode {
                    "observe" => Update::Observe(draw(t)),
                    "counted" => Update::Counted(draw(t), 1 + (t % 7) as u64),
                    _ => Update::Merge(std::array::from_fn(|i| draw(4 * t + i))),
                }
            })
        })
        .collect()
}

fn check(bank: &[[Update; LANES]], streams: usize, updates: usize) -> Result<usize> {
    let mut visits = None;
    for lane in 0..streams.min(LANES) {
        let mut values = Vec::new();
        let mut sum = BranchSamples::new();
        for (i, row) in bank.iter().cycle().take(updates).enumerate() {
            let u = *row.get(lane).ok_or("lane")?;
            u.apply(&mut sum)?;
            match u {
                Update::Observe(x) => values.push(x),
                Update::Counted(x, n) => values.extend(std::iter::repeat_n(x, n as usize)),
                Update::Merge(xs) => values.extend(xs),
            }
            // Bound the work of the slice oracle on long streams.
            if i < 16 || (i + 1).is_power_of_two() || i + 1 == updates {
                let expected = Branch::from_returns((), &values)?;
                let actual = sum.branch(())?;
                assert_eq!(actual.visits, expected.visits);
                assert_eq!(actual.value.to_bits(), expected.value.to_bits());
            }
        }
        assert_eq!(*visits.get_or_insert(values.len()), values.len());
    }
    visits
        .and_then(|n| n.checked_mul(streams))
        .ok_or(USAGE.into())
}

fn run(
    bank: &[[Update; LANES]],
    streams: usize,
    updates: usize,
    each: bool,
) -> std::result::Result<u64, Error> {
    let mut rows: Vec<BranchSamples> = (0..streams).map(|_| BranchSamples::new()).collect();
    let mut digest = 0_u64;
    for (i, group) in bank.iter().cycle().take(updates).enumerate() {
        for (dst, &update) in rows.iter_mut().zip(group.iter().cycle()) {
            update.apply(dst)?;
        }
        if each || i + 1 == updates {
            for stats in &rows {
                let b = stats.branch(())?;
                digest = digest.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ b.value.to_bits()
                    ^ b.visits;
            }
        }
    }
    Ok(digest)
}

fn peak() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or(USAGE)?;
    let read = args.next().ok_or(USAGE)?;
    let case = args.next().ok_or(USAGE)?;
    let streams: usize = args.next().ok_or(USAGE)?.parse()?;
    let updates: usize = args.next().ok_or(USAGE)?.parse()?;
    let repeats: usize = args.next().ok_or(USAGE)?.parse()?;
    let blocks: usize = args.next().as_deref().unwrap_or("11").parse()?;
    if args.next().is_some()
        || [streams, updates, repeats, blocks].contains(&0)
        || !matches!(mode.as_str(), "observe" | "counted" | "merge")
        || !matches!(read.as_str(), "each" | "final")
        || !matches!(case.as_str(), "fixed" | "signed" | "range" | "extreme")
    {
        return Err(USAGE.into());
    }
    let each = read == "each";
    let bank = tapes(&mode, &case, updates);
    let visits = check(&bank, streams, updates)?;
    let snapshots = streams * if each { updates } else { 1 };
    let batch = || run(black_box(&bank), streams, updates, each);
    let digest = batch()?;
    let mut times = Vec::with_capacity(blocks);
    for i in 0..blocks.checked_add(3).ok_or(USAGE)? {
        let start = Instant::now();
        for _ in 0..repeats {
            black_box(batch()?);
        }
        let ns = start.elapsed().as_nanos();
        if i >= 3 {
            times.push(ns);
        }
    }
    assert_eq!(digest, batch()?);
    let peak = peak().map_or_else(|| "-".to_owned(), |k| k.to_string());
    println!("mode,read,case,streams,updates,repeats,visits,snapshots,digest,peak_kib,block,ns");
    for (block, ns) in times.into_iter().enumerate() {
        println!(
            "{mode},{read},{case},{streams},{updates},{repeats},{visits},{snapshots},{digest:016x},{peak},{block},{ns}"
        );
    }
    Ok(())
}
