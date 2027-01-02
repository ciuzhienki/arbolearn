//! Generate one deterministic tree per setting, then read all alternatives.
mod controls;
#[path = "../defaults/method.rs"]
mod method;
mod read;
mod tasks;

use arbolearn::{
    model::{self, ModelSearch},
    redraw::{self, Method},
    rng::Rng,
};
use std::{
    fmt::Write,
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
use tasks::{Case, Model, Work};

const NAMES: [&str; 12] = [
    "T16", "T4", "R16", "R4", "U16", "V16", "P16", "Q16", "M16", "M4", "W16", "W4",
];

fn clock<T>(mut f: impl FnMut() -> T) -> (T, u128) {
    let start = Instant::now();
    let result = black_box(f());
    (result, start.elapsed().as_nanos())
}

fn median(f: impl Fn() -> u8) -> (u8, u128) {
    let samples: [_; 5] = std::array::from_fn(|_| clock(&f));
    assert!(samples.iter().all(|x| x.0 == samples[0].0));
    let mut times = samples.map(|x| x.1);
    times.sort_unstable();
    (samples[0].0, times[2])
}

struct Job<'a> {
    case: &'a Case,
    seed: u64,
    index: u32,
    prior: bool,
    rich: bool,
    budget: u32,
}

impl Job<'_> {
    fn search(&self, name: &str) -> String {
        let now = Instant::now();
        let (backup, alias) = match name {
            "M16" => (Method::Greedy, "T16"),
            "M4" => (Method::Greedy, "T4"),
            "W16" => (Method::Redraw, "T16"),
            "W4" => (Method::Redraw, "T4"),
            _ => (Method::Mean, name),
        };
        redraw::select(backup);
        let (cfg, spec) = method::plan(alias, self.budget, self.seed);
        let mut env = Model {
            case: self.case,
            prior: self.prior,
            rich: self.rich,
            work: Work::default(),
        };
        let mut tree = ModelSearch::new(&env.row(self.case.start), cfg).unwrap();
        tree.begin(spec).unwrap();
        model::single(&mut tree, &mut env, 1, || false).unwrap();
        let out = black_box(tree.outcome());
        let build = now.elapsed().as_nanos();
        assert_eq!(out.visits().1, u64::from(self.budget));
        assert_eq!(env.work.rows, env.work.steps + 1);
        let native = || median(|| black_box(&out).played_action().unwrap());
        let candidate = || median(|| read::decision(black_box(&out)));
        let ((old, nt), (pick, pt)) = if self.index % 2 == 0 {
            (native(), candidate())
        } else {
            let p = candidate();
            (native(), p)
        };
        let (k, kt) = clock(|| read::keep_n(&out));
        let ((plan, extract), et) = if self.case.route.is_some() {
            clock(|| read::materialize(&tree, self.case, self.rich, pick))
        } else {
            ((vec![], Work::default()), 0)
        };
        let audit = read::audit(&out, old, pick, k, backup == Method::Mean);
        let start = Instant::now();
        drop(tree);
        let dt = start.elapsed().as_nanos();
        let mut line = String::from("-");
        for a in plan {
            write!(line, "{a:x}").unwrap();
        }
        format!(
            "S {name} {} {build} {nt} {pt} {kt} {dt} {et} {extract} {line} {audit}",
            env.work
        )
    }
}

fn run(c: &Case, index: u32, seed: u64) -> String {
    let mut text = String::new();
    let mut rng = Rng::new(seed);
    for p in [0, 1] {
        for v in [0, 1] {
            for b in [32, 128] {
                let job = Job {
                    case: c,
                    seed,
                    index,
                    prior: p != 0,
                    rich: v != 0,
                    budget: b,
                };
                writeln!(text, "B {p} {v} {b}").unwrap();
                let mut names = NAMES.to_vec();
                names.extend(["Z", "I", "A"]);
                if c.route.is_some() {
                    names.extend(["B1", "B4"])
                } else {
                    names.push("AB")
                }
                rng.shuffle(&mut names);
                for code in names {
                    if NAMES.contains(&code) {
                        writeln!(text, "{}", job.search(code)).unwrap();
                    } else {
                        let mut work = Work::default();
                        let (a, ns) =
                            clock(|| controls::single(c, p != 0, v != 0, code, b, &mut work));
                        writeln!(text, "D {code} {a} {work} {ns}").unwrap();
                    }
                }
            }
        }
    }
    text
}

fn score(c: &Case) -> String {
    let (values, ns) = clock(|| controls::labels(c));
    let items: Vec<_> = values.iter().map(|(a, x)| format!("{a}:{x}")).collect();
    format!("{ns} {}", items.join(","))
}

// Check the shared planner against each declared label before any timed tree.
fn methods() {
    use arbolearn::search::{Config, Interior, Noise, RootPolicy, Spec};
    for name in NAMES {
        let (kind, cap) = name.split_at(1);
        let cap = cap.parse().unwrap();
        let rule = match kind {
            "T" | "M" | "W" => Interior::Tracking,
            "R" => Interior::Regularized,
            "U" => Interior::Uct { c: 0.4 },
            "V" => Interior::Uct { c: 1.4 },
            "P" | "Q" => Interior::Puct {
                c: if kind == "P" { 0.4 } else { 1.25 },
                fpu: 0.2,
                loss: None,
            },
            _ => unreachable!(),
        };
        let source = match name {
            "M4" | "W4" => "T4",
            "M16" | "W16" => "T16",
            _ => name,
        };
        for budget in [32, 128] {
            let (config, spec) = method::plan::<u8>(source, budget, 0);
            assert_eq!(
                config,
                Config {
                    seed: 0,
                    interior: rule,
                    ..Config::default()
                }
            );
            assert_eq!(
                spec,
                Spec {
                    root: RootPolicy::Halving { candidates: cap },
                    noise: Noise::Zero,
                    ..Spec::halving(budget)
                }
            );
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap();
    assert!(matches!(mode.as_str(), "search" | "labels"));
    if mode == "search" {
        methods();
        black_box(run(&Case::new(true, 0), 0, 0));
        black_box(run(&Case::new(false, 1), 1, 1));
    }
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let parts: Vec<_> = line.split_whitespace().collect();
        let [task, index, _, seed, key] = parts[..] else {
            panic!("input")
        };
        assert!(matches!(task, "L" | "F"));
        let (case, ns) = clock(|| Case::new(task == "L", seed.parse().unwrap()));
        let result = if mode == "labels" {
            score(&case)
        } else {
            run(&case, index.parse().unwrap(), key.parse().unwrap())
        };
        println!("C {line} {ns}\n{result}");
    }
}
