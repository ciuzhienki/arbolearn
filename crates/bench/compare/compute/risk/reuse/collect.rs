//! usage: reuse SEED FIRST COUNT
//! Compare two empirical models on a single stream of paid transitions.

#[path = "../evidence.rs"]
pub mod evidence;
#[path = "../score.rs"]
pub mod score;
#[path = "../search.rs"]
pub mod search;
#[path = "../task.rs"]
pub mod task;

use arbolearn::rng::Rng;
use evidence::{Counts, empty, pooled};
use search::{Evidence, Mode, Root};
use std::{
    cell::RefCell,
    env,
    io::{self, BufWriter, Write},
    process::ExitCode,
    time::{Duration, Instant},
};
use task::{DEPTH, Law, Step, Task};

const MODES: [(&str, Mode); 6] = [
    ("0", Mode::Fixed(0)),
    ("25", Mode::Fixed(1)),
    ("50", Mode::Fixed(2)),
    ("75", Mode::Fixed(3)),
    ("a", Mode::Adaptive),
    ("u", Mode::Uncertain),
];

const VIEWS: [(&str, &str, &[usize]); 5] = [
    ("old", "first", &[0]),
    ("inner", "inside", &[0, 1]),
    ("after", "later", &[0, 2]),
    ("plain", "joint", &[0, 1, 2]),
    ("extra", "tail", &[0, 1, 2, 3]),
];

#[derive(Default, Clone, Copy)]
struct Clock {
    collect: Duration,
    views: [Duration; 5],
}

type Hist = Vec<Vec<Vec<(Step, usize)>>>;
type Event = (usize, usize, Step);

fn blank(task: Task) -> Hist {
    (0..task.live())
        .map(|s| vec![vec![]; task.count(s)])
        .collect()
}

fn add(bins: &mut Hist, (s, a, step): Event) {
    let row = &mut bins[s][a];
    if let Some((_, n)) = row.iter_mut().find(|x| x.0 == step) {
        *n += 1;
    } else {
        row.push((step, 1));
    }
}

fn merge(task: Task, input: &[Hist], views: &[usize]) -> Vec<Vec<Counts>> {
    let mut rows: Vec<_> = (0..task.live()).map(|s| empty(task, s)).collect();
    for &i in views {
        for (s, row) in input[i].iter().enumerate() {
            for (a, bins) in row.iter().enumerate() {
                for &(step, n) in bins {
                    for _ in 0..n {
                        rows[s][a].add(step);
                    }
                }
            }
        }
    }
    rows
}

fn encode(out: &mut impl Write, hist: &Hist) -> io::Result<()> {
    write!(out, ",")?;
    for (s, menu) in hist.iter().enumerate() {
        for (a, bins) in menu.iter().enumerate() {
            for &(step, n) in bins {
                let key = (((5 * s + a) * 40 + step.dest) * 19 + step.duration) * 2
                    + usize::from(step.fell);
                write!(out, "{key:x}.{n:x}/")?;
            }
        }
    }
    Ok(())
}

// The four disjoint primitive sources are direct selections, skill interiors, later steps, and the censored tail. Direct skill bins separately describe whole commands.
fn record(
    task: Task,
    s: usize,
    row: &Evidence,
    log: &[Event],
    hist: &mut [Hist; 4],
) -> [usize; 17] {
    let c = row.ledger;
    let (accepted, discarded) = log.split_at(c.full + c.calls);
    assert_eq!(discarded.len(), c.tail);
    let (mut begin, mut early, mut unused, mut probes) = (0, 0, 0, 0);
    let (mut direct, mut inside, mut later) = (0, 0, 0);
    let mut counts = empty(task, s);
    for &(a, command, end, probe) in &row.samples {
        let steps = &accepted[begin..end];
        let (first, rest) = steps.split_at(command.duration);
        assert_eq!(first[0].0, s);
        let last = first.last().unwrap().2;
        assert_eq!((command.dest, command.fell), (last.dest, last.fell));
        assert!(first[..first.len() - 1].iter().all(|x| !x.2.fell));
        if probe {
            assert!(rest.is_empty());
            probes += command.duration;
        } else if steps.len() < DEPTH {
            assert_eq!(steps.last().unwrap().2.dest, task.live());
            early += 1;
            unused += DEPTH - steps.len();
        }
        counts[a].add(command);
        add(&mut hist[0], (s, a, command));
        if a == task.primitives() {
            for &obs in first {
                assert_eq!(obs.1, 1);
                add(&mut hist[1], obs);
                inside += 1;
            }
        } else {
            assert_eq!(first[0], (s, a, command));
            direct += 1;
        }
        for &obs in rest {
            add(&mut hist[2], obs);
            later += 1;
        }
        begin = end;
    }
    for &obs in discarded {
        add(&mut hist[3], obs);
    }
    for (observed, planned) in counts.iter().zip(&row.online) {
        assert_eq!(
            (observed.n, observed.calls, observed.hits),
            (planned.n, planned.calls, planned.hits)
        );
    }
    assert_eq!(begin, accepted.len());
    assert_eq!(probes, c.calls);
    assert_eq!(inside, c.skill_calls);
    assert_eq!(direct + inside + later, begin);
    assert_eq!(unused + c.full, DEPTH * c.visits);
    let goals = |slice: &[Event]| slice.iter().filter(|x| x.2.dest == task.live()).count();
    let falls = |slice: &[Event]| slice.iter().filter(|x| x.2.fell).count();
    [
        c.probes,
        c.calls,
        c.visits,
        c.full,
        c.tail,
        c.skills,
        c.skill_calls,
        c.delayed,
        c.switches,
        direct,
        later,
        early,
        unused,
        goals(discarded),
        falls(discarded),
        falls(accepted),
        goals(accepted),
    ]
}

fn collect(
    id: u64,
    band: usize,
    rng: &mut Rng,
    out: &mut impl Write,
    clocks: &mut [Clock; 6],
) -> io::Result<()> {
    let law = Law::draw(band, rng);
    let task = law.task;
    let mut draws = blank(task);
    let mut calibration = Rng::new(rng.next_u64());
    for s in 0..task.live() {
        for a in 0..task.primitives() {
            for _ in 0..8 {
                add(&mut draws, (s, a, law.sample(s, a, &mut calibration)));
            }
        }
    }
    let setup = merge(task, std::slice::from_ref(&draws), &[0]);
    let paid: usize = setup.iter().flatten().map(|x| x.calls).sum();
    let seeds: Vec<_> = (0..task.live()).map(|_| rng.next_u64()).collect();
    for cap in [96, 768] {
        writeln!(out, "case,{id},{band},{cap},{},{paid}", law.level)?;
        write!(out, "setup")?;
        encode(out, &draws)?;
        writeln!(out)?;
        let mut policies = vec![];
        for ((label, mode), clock) in MODES.into_iter().zip(clocks.iter_mut()) {
            let start = Instant::now();
            let mut hist = std::array::from_fn(|_| blank(task));
            let mut ledgers = vec![];
            for (s, &seed) in seeds.iter().enumerate() {
                let log = RefCell::new(Vec::with_capacity(cap));
                let sample = |state, action, r: &mut Rng| {
                    let step = law.sample(state, action, r);
                    log.borrow_mut().push((state, action, step));
                    step
                };
                let root = Root {
                    task,
                    state: s,
                    sample: &sample,
                    seed,
                    cap,
                };
                let row = root.run(mode);
                ledgers.push(record(task, s, &row, &log.into_inner(), &mut hist));
            }
            clock.collect += start.elapsed();
            for (i, (p, j, include)) in VIEWS.into_iter().enumerate() {
                let start = Instant::now();
                let model = merge(task, &hist, include);
                let [plain, joint] = pooled(&setup, &model);
                clock.views[i] += start.elapsed();
                policies.push((format!("{p}{label}"), plain));
                policies.push((format!("{j}{label}"), joint));
            }
            write!(out, "calls,{label}")?;
            for numbers in ledgers {
                write!(out, ",{}", numbers.map(|x| x.to_string()).join(":"))?;
            }
            writeln!(out)?;
            write!(out, "evidence,{label}")?;
            for source in &hist {
                encode(out, source)?;
            }
            writeln!(out)?;
        }
        for (label, actions) in policies {
            let text: String = actions
                .iter()
                .map(|&a| char::from_digit(a as u32, 10).unwrap())
                .collect();
            write!(out, "policy,{label},{text}")?;
            for value in score::evaluate(&law, &actions) {
                write!(out, ",{value:.12}")?;
            }
            writeln!(out)?;
        }
    }
    Ok(())
}

fn main() -> io::Result<ExitCode> {
    let args = env::args()
        .skip(1)
        .map(|s| s.parse::<u64>().ok())
        .collect::<Option<Vec<_>>>();
    let Some(&[seed, first, count]) = args.as_deref() else {
        eprintln!("usage: reuse SEED FIRST COUNT");
        return Ok(ExitCode::FAILURE);
    };
    if !(1..=10000).contains(&count) || first > u32::MAX as u64 {
        eprintln!("usage: reuse SEED FIRST COUNT");
        return Ok(ExitCode::FAILURE);
    }
    let mut out = BufWriter::new(io::stdout().lock());
    let mut clocks = [Clock::default(); 6];
    for id in first..first + count {
        for band in 0..4 {
            let mut rng = Rng::new(seed ^ (4 * id + band));
            collect(id, band as usize, &mut rng, &mut out, &mut clocks)?;
        }
    }
    out.flush()?;
    for ((label, _), t) in MODES.into_iter().zip(clocks) {
        eprintln!(
            "{label}\t{}\t{}",
            t.collect.as_nanos(),
            t.views.map(|v| v.as_nanos().to_string()).join("\t")
        );
    }
    Ok(ExitCode::SUCCESS)
}
