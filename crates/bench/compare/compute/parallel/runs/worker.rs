//! Pair two CPU libraries on an actual collection loop and fixed large-table calls.
use arbolearn::rl::{Discrete, Runner, state::RunnerState};
use arbolearn::rng::Rng;
use arbolearn_envs::{FrozenLake, Task as _};
use std::time::Instant;

mod x {
    use left as d;
    include!("adapter.rs");
}
mod y {
    use right as d;
    include!("adapter.rs");
}

type View = Discrete<usize, usize>;
const LANES: usize = 8;
const STEPS: usize = 128;
const GAMMA: f64 = 0.97;
const STATES: usize = 256;
const WIDTH: usize = 32;

// X and Y denote the first and second linked library.
const BLOCK: &[u8] = b"XXYYXXXXXYYYYYYXXY";

#[derive(Default, PartialEq, Eq)]
struct Report {
    words: Vec<u64>,
    streams: Vec<RunnerState<View>>,
    waves: Vec<[u64; 4]>,
    labels: Vec<(usize, usize)>,
    missing: Vec<usize>,
}

impl Report {
    fn fingerprint(&self) -> u64 {
        // Full equality is checked in memory. Hashes are for cross-process comparison.
        let mut h = 0xcbf29ce484222325_u64;
        let mut consume = |v: u64| {
            for b in v.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        };
        for &w in &self.words {
            consume(w)
        }
        for s in &self.streams {
            consume(s.elapsed as u64);
            consume(s.time_limit.map_or(0, |n| n.get()) as u64);
            consume(u64::from(s.reset_policy));
            consume(
                s.observation
                    .as_ref()
                    .map_or(u64::MAX, |obs| obs.state as u64),
            );
            if let Some(obs) = &s.observation {
                consume(obs.actions.len() as u64);
                for &action in &obs.actions {
                    consume(action as u64);
                }
            }
            for w in s.resets.into_iter().chain(s.dynamics).chain(s.actions) {
                consume(w)
            }
        }
        h
    }
}

struct Sample {
    times: [u128; 4],
    report: Report,
}

fn runners(first: u64) -> Vec<Runner<FrozenLake>> {
    (0..LANES)
        .map(|i| FrozenLake::default().runner(first.checked_add(i as u64).unwrap()))
        .collect()
}

#[derive(Clone, Copy)]
struct Task {
    name: &'static str,
    budget: u32,
    rows: usize,
}

const fn task(name: &'static str, budget: u32, rows: usize) -> Task {
    Task { name, budget, rows }
}
const WIDE: [Task; 11] = [
    task("one", 32, 64),
    task("pairs", 32, 64),
    task("cycle", 32, 64),
    task("unique", 32, 64),
    task("mask", 32, 64),
    task("late", 2, 64),
    task("unique", 2, 64),
    task("rare", 2, 64),
    task("tiny", 2, 8),
    task("narrow8", 2, 8),
    task("narrow64", 2, 64),
];

fn ids(first: u64, t: Task) -> Vec<usize> {
    let mut all: Vec<_> = (0..STATES).collect();
    Rng::new(first ^ 0xa111_fedc_3245_70de).shuffle(&mut all);
    (0..t.rows)
        .map(|i| {
            all[match t.name {
                "one" | "mask" => 0,
                "pairs" => i / 2,
                "cycle" => i % (t.rows / 2),
                "rare" if i + 1 == t.rows => i - 1,
                "late" if i == 63 => 32,
                "late" => i % 32,
                "unique" | "rare" | "tiny" | "narrow8" | "narrow64" => i,
                _ => unreachable!(),
            }]
        })
        .collect()
}

fn list(rows: &[usize]) -> String {
    rows.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn measure(
    name: &str,
    budget: u32,
    pattern: u64,
    mut left: impl FnMut() -> Sample,
    mut right: impl FnMut() -> Sample,
) -> Report {
    let mut reference = None;
    let blocks = match (budget, name) {
        (2, "tiny" | "narrow8") => 16,
        (2, _) => 4,
        _ => 2,
    };
    let mut times = Vec::with_capacity(2 + 18 * blocks);
    let order = b"XY"
        .iter()
        .copied()
        .chain((0..blocks as u64).flat_map(|i| {
            let swap = ((pattern >> (i / 2)) ^ i) & 1 != 0;
            BLOCK.iter().copied().map(move |v| {
                if swap {
                    if v == b'X' { b'Y' } else { b'X' }
                } else {
                    v
                }
            })
        }));
    for arm in order {
        let sample = if arm == b'X' { left() } else { right() };
        assert!(sample.times[1] > 0);
        times.push((arm, sample.times));
        if let Some(expected) = &reference {
            assert!(*expected == sample.report, "{name} failed equality");
        } else {
            reference = Some(sample.report);
        }
    }
    let expected = reference.unwrap();
    println!(
        "report\t{name}\t{budget}\t{pattern}\t{}\t{:016x}",
        expected.words.len(),
        expected.fingerprint()
    );
    for (i, (arm, [prepare, collect, finish, release])) in times.iter().enumerate() {
        println!(
            "time\t{name}\t{budget}\t{i}\t{}\t{prepare}\t{collect}\t{finish}\t{release}",
            char::from(*arm)
        );
    }
    expected
}

fn lake(first: u64, pattern: u64) {
    let start = Instant::now();
    let model = FrozenLake::default().model().unwrap();
    let model_ns = start.elapsed().as_nanos();
    let reference = model.value_iteration(GAMMA, 1e-11, 4000).unwrap();
    let value_ns = start.elapsed().as_nanos() - model_ns;
    let live: Vec<_> = (0..model.states())
        .filter(|&state| !model.legal(state).unwrap().is_empty())
        .collect();
    assert_eq!(live.len(), 11);
    println!("model\t{model_ns}\t{value_ns}\t{}", list(&live));
    let mut reference_path = None;
    for (name, cache) in [("teacher", false), ("lookup", true)] {
        let start = Instant::now();
        let a = left::Table::from_mdp(&model, GAMMA, Some(&reference.values)).unwrap();
        let ta = start.elapsed().as_nanos();
        let b = right::Table::from_mdp(&model, GAMMA, Some(&reference.values)).unwrap();
        let tb = start.elapsed().as_nanos() - ta;
        assert_eq!((a.states(), a.actions(), a.players()), (60, 4, 1));
        assert_eq!((b.states(), b.actions(), b.players()), (60, 4, 1));
        println!("pack\t{name}\t{ta}\t{tb}");
        let report = measure(
            name,
            32,
            pattern,
            || x::teach(&a, &live, first, cache),
            || y::teach(&b, &live, first, cache),
        );
        if let Some(prev) = &reference_path {
            assert!(*prev == report, "cache changed the collection");
        } else {
            for (i, [states, actions, ends, success]) in report.waves.iter().enumerate() {
                println!("wave\t{i}\t{states:08x}\t{actions:08x}\t{ends:08x}\t{success:02x}");
            }
            for (s, a) in &report.labels {
                println!("label\t{s}\t{a}");
            }
            println!("missing\t{}", list(&report.missing));
            reference_path = Some(report);
        }
    }
}

fn wide(first: u64, pattern: u64, check: bool) {
    let pack = |name: &str, width: usize| {
        let start = Instant::now();
        let a = x::graph(first, width);
        let ta = start.elapsed().as_nanos();
        let b = y::graph(first, width);
        let tb = start.elapsed().as_nanos() - ta;
        if !check {
            println!("pack\t{name}\t{ta}\t{tb}");
        }
        (a, b)
    };
    let wide = pack("wide", WIDTH);
    let narrow = pack("narrow", 4);
    let mut jobs = WIDE;
    Rng::new(first ^ 0xb7c4_389f_17b2_ef52).shuffle(&mut jobs);
    for (i, t) in jobs.into_iter().enumerate() {
        let (a, b) = if matches!(t.name, "narrow8" | "narrow64") {
            &narrow
        } else {
            &wide
        };
        let states = ids(first, t);
        let l = x::roots(t, &states);
        let r = y::roots(t, &states);
        if check {
            let left = x::verify(a, t, l);
            let right = y::verify(b, t, r);
            assert!(left == right);
        } else {
            println!("roots\t{}\t{}\t{}", t.name, t.budget, list(&states));
            measure(
                t.name,
                t.budget,
                pattern.rotate_right(1 + i as u32),
                || x::search(a, &l, t),
                || y::search(b, &r, t),
            );
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--check"] {
        wide(1, 0, true);
        assert!(x::guards() == y::guards());
        println!("checked tables, chance transitions, and caller row errors");
        return;
    }
    let [op, s, p]: [String; 3] = args.try_into().unwrap();
    assert_eq!(op, "--panel");
    let first = s.parse::<u64>().unwrap();
    let pattern = p.parse::<u64>().unwrap();
    assert!(first <= u64::MAX - 7);
    println!("panel\t3\t{first}\t{pattern}");
    lake(first, pattern);
    wide(first, pattern, false);
}
