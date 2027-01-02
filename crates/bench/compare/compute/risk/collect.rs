//! usage: risk SEED FIRST COUNT
//! Collect a paired policy and a primitive ledger for every policy comparison.

mod evidence;
mod score;
mod search;
mod task;

use arbolearn::rng::Rng;
use evidence::{Counts, empty, pooled};
use search::{Ledger, Mode, Root};
use std::{
    env,
    io::{self, BufWriter, Write},
    process::ExitCode,
    time::{Duration, Instant},
};
use task::{Law, Sample, Task};

const SETUP: usize = 8;
const MODES: [(&str, Mode); 6] = [
    ("0", Mode::Fixed(0)),
    ("25", Mode::Fixed(1)),
    ("50", Mode::Fixed(2)),
    ("75", Mode::Fixed(3)),
    ("a", Mode::Adaptive),
    ("u", Mode::Uncertain),
];

#[derive(Default)]
struct Timing {
    setup: Duration,
    search: [Duration; 6],
    pooled: [Duration; 6],
    evaluate: Duration,
}

impl Timing {
    fn report(&self) {
        for (i, (name, _)) in MODES.iter().enumerate() {
            eprintln!(
                "{name}\t{}\t{}",
                self.search[i].as_nanos(),
                self.pooled[i].as_nanos()
            );
        }
        eprintln!(
            "other\t{}\t{}",
            self.setup.as_nanos(),
            self.evaluate.as_nanos()
        );
    }
}

fn digits(actions: &[usize]) -> String {
    actions
        .iter()
        .map(|&a| char::from_digit(a as u32, 10).unwrap())
        .collect()
}

fn calibrate(task: Task, sample: &Sample<'_>, rng: &mut Rng) -> Vec<Vec<Counts>> {
    (0..task.live())
        .map(|s| {
            let mut row = empty(task, s);
            for (a, bin) in row.iter_mut().take(task.primitives()).enumerate() {
                for _ in 0..SETUP {
                    bin.add(sample(s, a, rng));
                }
            }
            row
        })
        .collect()
}

fn account(out: &mut impl Write, name: &str, ledger: &[Ledger]) -> io::Result<()> {
    write!(out, "calls,{name}")?;
    for c in ledger {
        write!(
            out,
            ",{}:{}:{}:{}:{}:{}:{}:{}:{}",
            c.probes,
            c.calls,
            c.visits,
            c.full,
            c.tail,
            c.skills,
            c.skill_calls,
            c.delayed,
            c.switches
        )?;
    }
    writeln!(out)
}

// Only this outer collector has access to the environment probabilities.
fn collect(
    id: u64,
    band: usize,
    rng: &mut Rng,
    out: &mut impl Write,
    timer: &mut Timing,
) -> io::Result<()> {
    let law = Law::draw(band, rng);
    let task = law.task;
    let sample = |s, a, r: &mut Rng| law.sample(s, a, r);
    let start = Instant::now();
    let setup = calibrate(task, &sample, &mut Rng::new(rng.next_u64()));
    let errors: usize = setup.iter().flatten().map(Counts::disagreements).sum();
    let falls: Vec<_> = setup
        .iter()
        .map(|row| row.iter().map(|x| x.hits).max().unwrap())
        .collect();
    let calibration = SETUP * task.live() * task.primitives();
    let variation = 6 * errors >= calibration;
    let seeds: Vec<_> = (0..task.live()).map(|_| rng.next_u64()).collect();
    timer.setup += start.elapsed();
    for cap in [96, 768] {
        writeln!(
            out,
            "case,{id},{band},{cap},{},{calibration},{errors},{}",
            law.level,
            digits(&falls)
        )?;
        let mut policies = Vec::<(String, Vec<usize>)>::new();
        let mut whole = Vec::new();
        for (i, (name, mode)) in MODES.into_iter().enumerate() {
            let start = Instant::now();
            let mut online = vec![];
            let mut cost = vec![];
            let mut safest = vec![];
            let mut full = vec![];
            let mut protected = [const { vec![] }; 4];
            for s in 0..task.live() {
                let root = Root {
                    task,
                    state: s,
                    seed: seeds[s],
                    sample: &sample,
                    cap,
                };
                let row = root.run(mode);
                if matches!(mode, Mode::Fixed(0)) {
                    full.push(row.best());
                    whole.push(row.whole());
                }
                if matches!(mode, Mode::Adaptive) {
                    let gate = if cap == 96 {
                        18 * calibration / 1184
                    } else {
                        0
                    };
                    let choices = if errors > gate || falls[s] >= SETUP / 2 {
                        row.restrictions(task, s, &setup[s], variation)
                    } else {
                        [whole[s]; 4]
                    };
                    for (policy, a) in protected.iter_mut().zip(choices) {
                        policy.push(a);
                    }
                }
                safest.push(row.safest());
                online.push(row.online);
                cost.push(row.ledger);
            }
            timer.search[i] += start.elapsed();
            account(out, name, &cost)?;
            if matches!(mode, Mode::Fixed(0)) {
                policies.push(("uct".into(), full));
                policies.push(("whole".into(), whole.clone()));
            }
            policies.push((format!("local{name}"), safest));
            if matches!(mode, Mode::Adaptive) {
                for (label, policy) in ["guard", "escape", "fall", "variation"]
                    .into_iter()
                    .zip(protected)
                {
                    policies.push((label.into(), policy));
                }
            }
            let start = Instant::now();
            let [plain, joint] = pooled(&setup, &online);
            timer.pooled[i] += start.elapsed();
            policies.push((format!("plain{name}"), plain));
            policies.push((format!("joint{name}"), joint));
        }
        // All per-cap policies are immutable before any exact scoring.
        for (name, policy) in policies {
            write!(out, "policy,{name},{}", digits(&policy))?;
            let start = Instant::now();
            let scores = score::evaluate(&law, &policy);
            timer.evaluate += start.elapsed();
            for value in scores {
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
        .map(|x| x.parse::<u64>().ok())
        .collect::<Option<Vec<_>>>();
    let Some(&[seed, first, count]) = args.as_deref() else {
        eprintln!("usage: risk SEED FIRST COUNT");
        return Ok(ExitCode::FAILURE);
    };
    if !(1..=10000).contains(&count) || first > u32::MAX as u64 {
        eprintln!("usage: risk SEED FIRST COUNT");
        return Ok(ExitCode::FAILURE);
    }
    let mut timer = Timing::default();
    let mut out = BufWriter::new(io::stdout().lock());
    for id in first..first + count {
        for band in 0..4 {
            let mut rng = Rng::new(seed ^ (4 * id + band));
            collect(id, band as usize, &mut rng, &mut out, &mut timer)?;
        }
    }
    out.flush()?;
    timer.report();
    Ok(ExitCode::SUCCESS)
}
