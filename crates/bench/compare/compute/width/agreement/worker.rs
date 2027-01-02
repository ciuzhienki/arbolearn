//! One serial worker, with no access to the scorer until a unit ends.

#[cfg(test)]
mod checks;
mod panels;

use arbolearn::agreement::{Rule, select};
use panels::Panel;
use std::io::{self, BufRead};
use std::time::Instant;

fn flag(s: &str) -> bool {
    match s {
        "1" => true,
        "0" => false,
        _ => panic!("bad flag"),
    }
}

fn setting(method: &str) -> (Rule, &str) {
    if method == "Z" {
        return (Rule::Mean, "Z");
    }
    let (rule, root) = method.split_once('.').unwrap();
    assert!(matches!(root, "T16" | "T4" | "T2" | "Q16"));
    (
        match rule {
            "Mean" => Rule::Mean,
            "Pair" => Rule::Pair,
            "Middle" => Rule::Middle,
            "Mix" => Rule::Mix,
            _ => panic!("bad backup"),
        },
        root,
    )
}

fn main() {
    let mut lines = io::stdin().lock().lines().map(Result::unwrap);
    while let Some(line) = lines.next() {
        let ["begin", family, id, key] = line.split_whitespace().collect::<Vec<_>>()[..] else {
            panic!("bad unit")
        };
        assert!(matches!(family, "G" | "S"));
        let market = family == "S";
        let seed: u64 = key.parse().unwrap();
        let start = Instant::now();
        let panel = Panel::new(market, seed);
        let build = start.elapsed().as_nanos();
        println!("B\t{family}\t{id}\t{seed}\t{build}");
        loop {
            let cmd = lines.next().expect("missing score request");
            if cmd == "score" {
                break;
            }
            let ["play", slot, key, prior, leaf, limit, name] =
                cmd.split_whitespace().collect::<Vec<_>>()[..]
            else {
                panic!("bad play")
            };
            let slot = slot.parse().unwrap();
            let key = key.parse().unwrap();
            let visits = limit.parse().unwrap();
            let informed = flag(prior);
            let rich = flag(leaf);
            let (rule, root) = setting(name);
            let start = Instant::now();
            select(rule);
            let out = panel.play(slot, key, informed, rich, visits, root);
            let ns = start.elapsed().as_nanos();
            println!(
                "P\t{slot}\t{key}\t{prior}\t{leaf}\t{visits}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ns}",
                out.action, out.visits, out.rows, out.moves, out.admitted, out.tried, out.peak
            );
        }
        let start = Instant::now();
        let actions = panel.solve();
        let elapsed = start.elapsed().as_nanos();
        println!("E\t{actions}\t{elapsed}");
        for slot in 0..if market { 8 } else { 1 } {
            let start = Instant::now();
            let text = panel.describe(slot);
            let ns = start.elapsed().as_nanos();
            println!("L\t{slot}\t{text}\t{ns}");
        }
    }
}
