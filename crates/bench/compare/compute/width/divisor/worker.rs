//! Measure one choice at a time. The oracle runs only after the last method.
#![allow(
    clippy::duplicate_mod,
    reason = "The Othello adapter keeps the same private plan as its original study."
)]

mod boxes;
#[cfg(test)]
mod checks;
mod jobs;
#[path = "../defaults/method.rs"]
mod method;
#[path = "../agreement/panels.rs"]
mod panels;

pub use arbolearn::{driver, game, rng};
use arbolearn::{
    quotients::{Method, select},
    search::{Config, Interior, Spec},
};
pub use panels::Play;
use std::io::{self, BufRead};
use std::time::Instant;

// Native Dots uses scores from 0 through 9. Index constants use the
// same relative units as in a game with utilities from -1 through 1.
fn plan<A>(name: &str, visits: u32, seed: u64) -> (Config, Spec<A>) {
    let (name, factor) = name.strip_prefix("boxes/").map_or((name, 1.), |m| (m, 4.5));
    let (mut cfg, spec) = method::plan(name, visits, seed);
    match &mut cfg.interior {
        Interior::Uct { c } => *c *= factor,
        Interior::Puct { c, fpu, .. } => {
            *c *= factor;
            *fpu *= factor;
        }
        _ => {}
    }
    (cfg, spec)
}

enum Unit {
    Game(panels::Panel),
    Boxes(boxes::Panel),
    Queue(jobs::Panel),
}

impl Unit {
    fn new(family: &str, seed: u64) -> Self {
        match family {
            "G" => Self::Game(panels::Panel::new(false, seed)),
            "D" => Self::Boxes(boxes::Panel::new(seed)),
            "J" => Self::Queue(jobs::Panel::new(seed)),
            _ => panic!("unknown problem"),
        }
    }

    fn solve(&self) -> u64 {
        match self {
            Self::Game(p) => p.solve(),
            Self::Boxes(p) => p.solve(),
            Self::Queue(p) => p.solve(),
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Game(p) => p.describe(0),
            Self::Boxes(p) => p.describe(0),
            Self::Queue(p) => p.describe(0),
        }
    }

    fn decide(&self, key: u64, informed: bool, rich: bool, b: u32, method: &str) -> (Play, u128) {
        let (rule, root) = match method {
            "W16" => (Method::Webster, "T16"),
            "W4" => (Method::Webster, "T4"),
            "M16" => (Method::Mode, "T16"),
            "M4" => (Method::Mode, "T4"),
            "Z" | "T16" | "T4" | "U16" | "V16" | "P16" | "Q16" | "R16" | "G16" => {
                (Method::Tracking, method)
            }
            _ => panic!("unregistered allocator"),
        };
        let adjusted;
        let root = if matches!(self, Self::Boxes(_)) && root != "Z" {
            adjusted = format!("boxes/{root}");
            &adjusted
        } else {
            root
        };
        let start = Instant::now();
        select(rule);
        let p = match self {
            Self::Game(g) => g.play(0, key, informed, rich, b, root),
            Self::Boxes(g) => g.play(0, key, informed, rich, b, root),
            Self::Queue(g) => g.play(0, key, informed, rich, b, root),
        };
        (p, start.elapsed().as_nanos())
    }
}

fn main() {
    let mut lines = io::stdin().lock().lines().map(Result::unwrap);
    while let Some(info) = lines.next() {
        let ["unit", kind, index, origin, key] = info.split_whitespace().collect::<Vec<_>>()[..]
        else {
            panic!("invalid header")
        };
        let seed = origin.parse().unwrap();
        let noise = key.parse().unwrap();
        let start = Instant::now();
        let task = Unit::new(kind, seed);
        let setup = start.elapsed().as_nanos();
        println!("B\t{kind}\t{index}\t{seed}\t{noise}\t{setup}");
        loop {
            let cmd = lines.next().expect("missing end");
            if cmd == "end" {
                break;
            }
            let [prior, copies, budget, name] = cmd.split_whitespace().collect::<Vec<_>>()[..]
            else {
                panic!("bad job")
            };
            let b = budget.parse().unwrap();
            let flag = |v| match v {
                "1" => true,
                "0" => false,
                _ => panic!("bad flag"),
            };
            let (p, ns) = task.decide(noise, flag(prior), flag(copies), b, name);
            println!(
                "P\t{prior}\t{copies}\t{b}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ns}",
                p.action, p.visits, p.rows, p.moves, p.admitted, p.tried, p.peak
            );
        }
        let start = Instant::now();
        let actions = task.solve();
        let solve = start.elapsed().as_nanos();
        let start = Instant::now();
        let label = task.describe();
        let note = start.elapsed().as_nanos();
        println!("E\t{actions}\t{solve}\t{label}\t{note}");
    }
}
