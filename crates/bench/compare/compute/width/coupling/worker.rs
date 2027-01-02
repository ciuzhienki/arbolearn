//! Serial packet search with a separate full pass to retain every evaluation.

pub use arbolearn::{driver, game, rng};
#[cfg(test)]
mod checks;
#[path = "../../../../../../src/_testing/dots.rs"]
pub mod dots;
mod gameplay;
mod simulate;

use crate::dots::Dots;
use crate::game::{Game, GeneralSum};
use crate::gameplay::{Plant, START, Simulation, Tagged};
use crate::simulate::{Counts, Engine, Points, RULES, Rule};
use arbolearn::search::{Config, Evaluation, Noise, Search, Spec, Status};
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
struct Job {
    visits: u32,
    search: u64,
    draws: u64,
    shuffle: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Decision {
    action: u8,
    requests: usize,
    counts: Counts,
}

#[derive(Debug, PartialEq, Eq)]
struct Batch<S> {
    leaves: Vec<(S, u8)>,
    answers: Vec<Points>,
}

#[derive(Debug, PartialEq, Eq)]
struct Trace<S> {
    visits: Vec<(u8, u32)>,
    route: Vec<(u32, usize)>,
    packets: Vec<Batch<S>>,
}

impl<S> Trace<S> {
    fn empty() -> Self {
        Self {
            visits: vec![],
            route: vec![],
            packets: vec![],
        }
    }
}

fn choose<S: Simulation, const N: usize, const RECORD: bool>(
    start: S,
    job: Job,
    rule: Rule,
    trace: &mut Trace<S>,
) -> Decision {
    let root = Tagged {
        state: start,
        first: [START; N],
    };
    let mut search = Search::new(
        root,
        Config {
            seed: job.search,
            ..Config::default()
        },
    );
    let mut spec = Spec::halving(job.visits);
    spec.noise = Noise::Zero;
    search.begin(spec).unwrap();
    let limit = search.packet_limit();
    assert_eq!(limit, job.visits / 32);
    let mut engine = Engine::new(job.draws, rule);
    let mut actions = Vec::new();
    let priors = [1.0; 24];
    let mut pending = Vec::new();
    let mut packet = Vec::new();
    let mut replies = Vec::new();
    let mut counts = Counts::default();
    let mut requests = 0;
    loop {
        let step = search.step(limit, &mut pending);
        if RECORD {
            trace.route.push((step.placed, pending.len()));
        }
        if matches!(step.status, Status::Finished(_)) {
            assert!(pending.is_empty());
            break;
        }
        assert!(step.placed != 0 || !pending.is_empty());
        if pending.is_empty() {
            continue;
        }
        packet.clear();
        for r in &pending {
            let first = r.state.first.first().copied().unwrap_or(START);
            if N > 0 {
                assert_eq!(first == START, requests == 0);
            }
            packet.push((r.state.state, first));
        }
        requests += pending.len();
        counts.add(engine.evaluate(&packet, &mut replies));
        if RECORD {
            trace.packets.push(Batch {
                leaves: packet.clone(),
                answers: replies.clone(),
            });
        }
        for (r, &p) in pending.drain(..).zip(&replies) {
            actions.clear();
            r.state.legal_actions(&mut actions);
            let score = Evaluation {
                value: GeneralSum(p.map(f64::from)),
                actions: &actions,
                priors: &priors[..actions.len()],
            };
            search.resolve(r.token, score).unwrap();
        }
    }
    let outcome = search.outcome();
    let action = outcome.played_action().unwrap();
    if RECORD {
        trace.visits = outcome
            .actions()
            .iter()
            .map(|a| (a.action, a.new_visits))
            .collect();
        assert_eq!(trace.visits.iter().map(|e| e.1).sum::<u32>(), job.visits);
        assert!(requests <= job.visits as usize + 1);
    }
    Decision {
        action,
        requests,
        counts,
    }
}

// Time only the decisions. The tagged pass below compares complete traces.
fn timed<S: Simulation>(root: S, job: Job) -> ([Decision; 5], [[u128; 5]; 5], [usize; 5]) {
    let mut order = [0, 1, 2, 3, 4];
    let mut rng = rng::Rng::new(job.shuffle);
    for j in (1..order.len()).rev() {
        let i = simulate::slot((j + 1) as u8, || rng.next_u64());
        order.swap(j, usize::from(i));
    }
    let mut times = [[0; 5]; 5];
    let mut summary = [const { None }; 5];
    for pass in 0..5 {
        for slot in 0..5 {
            let key = order[(slot + pass) % 5];
            let rule = RULES[key];
            let mut trace = Trace::empty();
            let start = Instant::now();
            let result = if rule == Rule::Plain {
                choose::<_, 0, false>(root, job, rule, &mut trace)
            } else {
                choose::<_, 1, false>(root, job, rule, &mut trace)
            };
            times[key][pass] = start.elapsed().as_nanos();
            if let Some(prior) = &summary[key] {
                assert_eq!(&result, prior);
            }
            summary[key] = Some(result);
        }
    }
    (summary.map(Option::unwrap), times, order)
}

fn counts(out: &mut impl Write, c: Counts) -> io::Result<()> {
    write!(out, " {} {} {} {}", c.choices, c.shocks, c.hits, c.peak)
}

fn dump<S: Simulation>(out: &mut impl Write, t: &Trace<S>) -> io::Result<()> {
    for (a, n) in &t.visits {
        write!(out, " {a}:{n}")?;
    }
    write!(out, " |")?;
    for (p, n) in &t.route {
        write!(out, " {p}:{n}")?;
    }
    write!(out, " |")?;
    for batch in &t.packets {
        for (&(state, tag), [a, b]) in batch.leaves.iter().zip(&batch.answers) {
            write!(out, " {tag}:{}:{a}:{b}", state.code())?;
        }
    }
    writeln!(out)
}

fn run<S: Simulation + std::fmt::Debug>(root: S, job: Job, out: &mut impl Write) -> io::Result<()> {
    let (decisions, times, order) = timed(root, job);
    write!(out, "W {}", root.code())?;
    for index in order {
        write!(out, " {index}")?;
    }
    writeln!(out)?;
    let mut baseline = Trace::empty();
    let mut shared = Trace::empty();
    for (j, rule) in RULES.into_iter().enumerate() {
        let mut trace = Trace::empty();
        let start = Instant::now();
        let d = choose::<_, 1, true>(root, job, rule, &mut trace);
        let audit = start.elapsed().as_nanos();
        assert_eq!(d, decisions[j]);
        write!(out, "L {rule:?} {} {}", d.action, d.requests)?;
        counts(out, d.counts)?;
        for time in times[j] {
            write!(out, " {time}")?;
        }
        write!(out, " {audit} |")?;
        dump(out, &trace)?;
        match rule {
            Rule::Plain => baseline = trace,
            Rule::Map => shared = trace,
            Rule::Join => assert_eq!(trace, shared),
            _ => {}
        }
    }
    let mut reference = Vec::new();
    for rule in RULES {
        let mut results = Vec::new();
        let mut counts_all = Counts::default();
        let start = Instant::now();
        let mut engine = Engine::new(job.draws, rule);
        for batch in &baseline.packets {
            let mut answers = Vec::new();
            counts_all.add(engine.evaluate(&batch.leaves, &mut answers));
            results.push(answers);
        }
        drop(engine);
        let elapsed = start.elapsed().as_nanos();
        write!(out, "F {rule:?}")?;
        counts(out, counts_all)?;
        write!(out, " {elapsed} |")?;
        for [x, y] in results.iter().flatten() {
            write!(out, " {x}:{y}")?;
        }
        writeln!(out)?;
        match rule {
            Rule::Plain => {
                assert_eq!(counts_all, decisions[0].counts);
                assert!(
                    baseline
                        .packets
                        .iter()
                        .zip(&results)
                        .all(|(b, r)| b.answers == *r)
                );
            }
            Rule::Map => reference = results,
            Rule::Join => assert_eq!(results, reference),
            _ => {}
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut items = line.split_ascii_whitespace();
        let name = items.next().unwrap();
        let mut number = || items.next().unwrap().parse::<u64>().unwrap();
        let job = Job {
            visits: u32::try_from(number()).unwrap(),
            search: number(),
            draws: number(),
            shuffle: number(),
        };
        assert!(matches!(job.visits, 128 | 256));
        match name {
            "Boxes" => {
                let game = Dots::<2> {
                    edges: u32::try_from(number()).unwrap(),
                    scores: [
                        u8::try_from(number()).unwrap(),
                        u8::try_from(number()).unwrap(),
                    ],
                    rows: 3,
                    cols: 3,
                    mover: u8::try_from(number()).unwrap(),
                };
                assert!(game.edges < (1 << 24) && game.remaining_edges() == 8 && game.mover < 2);
                assert!(game.scores.iter().all(|&n| n <= 9));
                run(game, job, &mut out)?;
            }
            "Maintenance" => {
                let game = Plant {
                    damage: u8::try_from(number()).unwrap(),
                    repair: u8::try_from(number()).unwrap(),
                    reset: u8::try_from(number()).unwrap(),
                    low: u8::try_from(number()).unwrap(),
                    high: u8::try_from(number()).unwrap(),
                    left: 20,
                    chance: false,
                };
                assert!(
                    game.damage <= 7
                        && (4..=9).contains(&game.repair)
                        && (12..=24).contains(&game.reset)
                );
                assert!((1..=3).contains(&game.low) && (1..=3).contains(&game.high));
                run(game, job, &mut out)?;
            }
            _ => panic!("unknown game"),
        }
        assert!(items.next().is_none());
    }
    out.flush()
}
