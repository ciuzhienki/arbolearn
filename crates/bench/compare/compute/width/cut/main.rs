//! Fresh serial decisions with a second, separately timed final comparison.
mod boxes;
mod controls;
mod method;
mod monitor;
mod ship;
mod tasks;

pub use arbolearn::{driver, game, rng};
use arbolearn::{
    model::{self, ModelSearch},
    redraw,
    rng::Rng,
    search::{Config, Environment, Interior, Outcome, Spec, StopReason, cut},
};
use std::{
    cell::RefCell,
    fmt::Write,
    hint::black_box,
    io::{self, BufRead, Write as _},
    time::Instant,
};
use tasks::{Case, Model, Work};

#[derive(Default, Clone, Copy)]
pub struct Play {
    action: u8,
    visits: u64,
    rows: u64,
    moves: u64,
    admitted: u64,
    tried: u64,
    peak: u64,
}

// Only UCT has an absolute index scale here. Keep the earlier Dots conversion.
fn plan<A>(root: &str, budget: u32, key: u64) -> (Config, Spec<A>) {
    let (mut config, spec) = method::plan(root, budget, key);
    if let Interior::Uct { c } = &mut config.interior {
        *c *= 4.5;
    }
    (config, spec)
}

#[derive(Default)]
struct Final {
    probe: bool,
    improve: bool,
    other: Option<u8>,
    boundary: usize,
    survivors: u64,
    proof: bool,
    order: Vec<(u8, u64)>,
    extra: u128,
}

thread_local! {
    static LAST: RefCell<Final> = RefCell::new(Final::default());
}

// The measured search performs its own first read. Neither diagnostic read can affect it.
fn played<G: Environment<Action = u8>>(out: &Outcome<'_, G>) -> u8 {
    LAST.with_borrow_mut(|f| {
        cut::read(f.improve);
        let action = black_box(out.played_action().unwrap());
        let start = Instant::now();
        f.boundary = cut::inspect(|s| s.rows.len());
        if f.probe {
            cut::read(!f.improve);
            f.other = Some(black_box(out.played_action().unwrap()));
        }
        f.survivors = out
            .halving()
            .unwrap()
            .survivors()
            .fold(0, |m, a| m | 1 << a);
        f.proof = match out.stop_reason().unwrap() {
            StopReason::Solved => true,
            StopReason::Budget => false,
            _ => panic!("unexpected stop"),
        };
        for (a, n, visits) in out.visit_counts() {
            assert_eq!(n, visits);
            f.order.push((a, n));
        }
        f.extra = start.elapsed().as_nanos();
        action
    })
}

fn trace(f: &Final) -> String {
    if f.order.is_empty() {
        return "-".to_owned();
    }
    let mut text = format!("{}:{}:{}", u8::from(f.proof), f.survivors, f.boundary);
    for (a, n) in &f.order {
        write!(text, ",{a}:{n}").unwrap();
    }
    cut::inspect(|s| {
        for p in &s.phases {
            write!(text, "/{}:{}", p.end, p.after).unwrap();
        }
        for q in &s.rows {
            write!(
                text,
                "|{}:{}:{:x}:{:x}:{:x}:{:x}:{}",
                q.slot,
                q.visits,
                q.base.to_bits(),
                q.scale.to_bits(),
                q.raw.to_bits(),
                q.price.to_bits(),
                q.sign
            )
            .unwrap();
            if let Some((reward, initial, cached)) = q.anchor {
                write!(
                    text,
                    ":{:x}:{:x}:{:x}",
                    reward.to_bits(),
                    initial.to_bits(),
                    cached.to_bits()
                )
                .unwrap();
            }
            if let Some((lo, hi)) = q.bounds {
                write!(text, ":{:x}:{:x}", lo.to_bits(), hi.to_bits()).unwrap();
            }
            for &(n, x) in &s.offers[q.from..q.to] {
                write!(text, ",{n}:{:x}", x.to_bits()).unwrap();
            }
        }
    });
    text
}

enum World {
    Board(boxes::Panel),
    Contract(ship::Panel),
    Deterministic(Case),
}

impl World {
    fn new(task: &str, seed: u64) -> Self {
        match task {
            "L" | "F" => Self::Deterministic(Case::new(task == "L", seed)),
            "D" => Self::Board(boxes::Panel::new(seed)),
            "R" => Self::Contract(ship::Panel::new(seed)),
            _ => panic!("task"),
        }
    }

    fn labels(&self) -> String {
        match self {
            Self::Board(p) => {
                assert_eq!(p.solve(), 16);
                p.describe(0)
            }
            Self::Contract(p) => {
                assert_eq!(p.solve(), 8);
                p.describe()
            }
            Self::Deterministic(c) => controls::labels(c)
                .into_iter()
                .map(|(a, v)| format!("{a}:{v}"))
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

struct Decision<'a> {
    world: &'a World,
    key: u64,
    prior: bool,
    rich: bool,
    budget: u32,
}

impl Decision<'_> {
    fn model(&self, case: &Case, method: &str, work: &mut Work) -> Play {
        if matches!(method, "Z" | "AB" | "B4") {
            let action = controls::single(case, self.prior, self.rich, method, self.budget, work);
            return Play {
                action,
                rows: work.rows.into(),
                moves: work.simulated.into(),
                ..Play::default()
            };
        }
        let (cfg, spec) = method::plan(method, self.budget, self.key);
        let mut model = Model {
            case,
            prior: self.prior,
            rich: self.rich,
            work: Work::default(),
        };
        let mut tree = ModelSearch::new(&model.row(case.start), cfg).unwrap();
        tree.begin(spec).unwrap();
        model::single(&mut tree, &mut model, 1, || false).unwrap();
        *work = model.work;
        let out = tree.outcome();
        let mut p = Play {
            action: played(&out),
            visits: out.visits().1,
            rows: work.rows.into(),
            moves: work.simulated.into(),
            admitted: out
                .halving()
                .unwrap()
                .candidates()
                .fold(0, |m, a| m | (1 << a)),
            ..Play::default()
        };
        for (a, n, _) in out.visit_counts() {
            if n > 0 {
                p.tried |= 1 << a;
                p.peak = p.peak.max(n);
            }
        }
        p
    }

    fn collect(&self, method: &str) -> (String, u128, u128) {
        let mut work = Work::default();
        let time = Instant::now();
        let improve = method == "C16";
        cut::begin(improve);
        LAST.with_borrow_mut(|f| {
            f.order.clear();
            *f = Final {
                probe: matches!(method, "T16" | "C16"),
                improve,
                order: std::mem::take(&mut f.order),
                ..Final::default()
            };
        });
        let root = if matches!(method, "AB" | "B4") {
            method
        } else {
            let (backup, root) = monitor::setting(
                if improve { "T16" } else { method },
                matches!(self.world, World::Contract(_)),
            );
            redraw::select(backup);
            root
        };
        let (k, p, v, b) = (self.key, self.prior, self.rich, self.budget);
        let choice = black_box(match self.world {
            World::Board(g) => g.play(0, k, p, v, b, root),
            World::Contract(g) => g.play(k, p, v, b, root),
            World::Deterministic(g) => self.model(g, root, &mut work),
        });
        let ns = time.elapsed().as_nanos();
        if matches!(self.world, World::Contract(_)) {
            assert!(matches!(monitor::reason(choice), "budget" | "direct"));
        }
        let mut moves = choice.moves;
        let mut probes = u64::from(work.probes);
        if matches!(self.world, World::Board(_)) && p {
            probes = if root == "Z" {
                16
            } else {
                moves / if v { 5 } else { 2 }
            };
            moves -= probes;
        }
        if matches!(self.world, World::Contract(_)) && root != "Z" {
            probes = 8 * choice.rows;
        }
        LAST.with_borrow(|f| {
            let other = f.other.map_or("-".to_owned(), |a| a.to_string());
            let line = format!(
                "{method} {} {other} {} {} {} {moves} {probes} {} {} {} {}",
                choice.action,
                choice.visits,
                choice.rows,
                work.steps,
                choice.admitted,
                choice.tried,
                choice.peak,
                trace(f),
            );
            (line, ns - f.extra, f.extra)
        })
    }

    fn block(&self, rng: &mut Rng, text: &mut String) {
        let mut methods = vec!["C16", "T16", "M16", "W16", "Z"];
        match self.world {
            World::Board(_) => methods.push("U4"),
            World::Contract(_) => methods.extend(["U4", "W4"]),
            World::Deterministic(case) if case.route.is_some() => methods.push("B4"),
            World::Deterministic(_) => {
                methods.push("AB");
                if self.budget == 32 {
                    methods.push("P16");
                }
            }
        }
        rng.shuffle(&mut methods);
        let mut rows: Vec<_> = methods.iter().map(|m| self.collect(m)).collect();
        for reversed in [true, false] {
            for offset in 0..methods.len() {
                let i = if reversed {
                    methods.len() - 1 - offset
                } else {
                    offset
                };
                if matches!(methods[i], "T16" | "C16") {
                    let (again, t, audit) = self.collect(methods[i]);
                    assert_eq!(again, rows[i].0);
                    writeln!(text, "P {} {t} {audit}", methods[i]).unwrap();
                }
            }
        }
        for (line, t, audit) in rows.drain(..) {
            writeln!(text, "S {line} {t} {audit}").unwrap();
        }
    }
}

fn panel(world: &World, key: u64, emit: bool) -> String {
    let mut text = String::new();
    let mut rng = Rng::new(key);
    for prior in [false, true] {
        for rich in [false, true] {
            for budget in [32, 128] {
                let d = Decision {
                    world,
                    key,
                    prior,
                    rich,
                    budget,
                };
                writeln!(text, "B {} {} {budget}", u8::from(prior), u8::from(rich)).unwrap();
                d.block(&mut rng, &mut text);
                if emit {
                    print!("{text}");
                    io::stdout().flush().unwrap();
                    text.clear();
                }
            }
        }
    }
    text
}

fn main() {
    let mode = std::env::args().nth(1).unwrap();
    assert!(matches!(mode.as_str(), "search" | "labels"));
    if mode == "search" {
        for task in ["L", "F", "D", "R"] {
            black_box(panel(&World::new(task, 7), 11, false));
        }
    }
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let parts: Vec<_> = line.split_whitespace().collect();
        let [task, _, _, seed, key] = parts[..] else {
            panic!("five inputs")
        };
        let now = Instant::now();
        let world = World::new(task, seed.parse().unwrap());
        let setup = now.elapsed().as_nanos();
        println!("H {line} {setup}");
        let start = Instant::now();
        if mode == "search" {
            panel(&world, key.parse().unwrap(), true);
        } else {
            println!("{}", world.labels());
        }
        println!("E {}", start.elapsed().as_nanos());
        io::stdout().flush().unwrap();
    }
}
