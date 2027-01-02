//! Serial deployment and exact first-action labels for the implicit planning tasks.

mod plan;
mod world;

use std::{
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
use world::{Model, Task};

fn run(task: Task, cap: i32, seed: u64, b: usize, name: &str) -> String {
    let start = Instant::now();
    let mut env = Model::new(task, cap, seed);
    let setup = start.elapsed().as_nanos();
    let result = if name == "play" || name.starts_with(['n', 'l']) {
        plan::native(&mut env, b, name)
    } else {
        plan::direct(&mut env, b, name)
    };
    let rows = env.rows();
    let opened = env.opened;
    let slots = env.slots;
    let ends = env.terminals;
    drop(env);
    let elapsed = start.elapsed().as_nanos();
    assert!(rows <= b && rows <= result.visits);
    if name != "z" {
        for choice in [result.action, result.read] {
            assert_ne!(opened & (1u128 << choice), 0);
        }
    }
    format!(
        "D\t{b}\t{name}\t{}\t{}\t{opened:x}\t{}\t{rows}\t{ends}\t{slots}\t{}\t{}\t{}\t{setup}\t{}\t{}\t{elapsed}",
        result.action,
        result.read,
        result.visits,
        result.checked,
        result.reread,
        u8::from(result.proof),
        result.choose_ns,
        result.read_ns
    )
}

fn main() -> io::Result<()> {
    let mut writer = BufWriter::new(io::stdout().lock());
    for input in io::stdin().lock().lines() {
        let line = input?;
        let mut words = line.split_whitespace();
        let task = match words.next().unwrap() {
            "route" => Task::Route,
            "queue" => Task::Queue,
            _ => panic!("unknown task"),
        };
        let cap = words.next().unwrap().parse().unwrap();
        let seed = words.next().unwrap().parse().unwrap();
        let outcomes = words
            .map(|job| {
                let (b, name) = job.split_once(':').unwrap();
                run(task, cap, seed, b.parse().unwrap(), name)
            })
            .collect::<Vec<_>>();
        let start = Instant::now();
        let truth = world::labels(task, cap, seed);
        let elapsed = start.elapsed().as_nanos();
        write!(writer, "W\t{seed}")?;
        for value in truth {
            write!(writer, "\t{value}")?;
        }
        writeln!(writer, "\t{elapsed}")?;
        for entry in outcomes {
            writeln!(writer, "{entry}")?;
        }
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_choice_is_legal_and_proofs_cover_their_scope() {
        for task in [Task::Route, Task::Queue] {
            for cap in [2048, 8192] {
                for seed in [7, 93, 77, 125] {
                    let truth = world::labels(task, cap, seed);
                    for b in [32, 64] {
                        for name in [
                            "z", "b", "p", "d", "q", "f2", "e8", "f32", "rf2", "re8", "g4", "m50",
                            "play", "l2", "n8", "l32",
                        ] {
                            let text = run(task, cap, seed, b, name);
                            let fields = text.split_whitespace().collect::<Vec<_>>();
                            if fields[12] == "1" {
                                let action = fields[3].parse::<usize>().unwrap();
                                let mask = u128::from_str_radix(fields[5], 16).unwrap();
                                let partial = name.starts_with(['f', 'e', 'g', 'm']);
                                let best = (0..128)
                                    .filter(|&i| !partial || mask & (1 << i) != 0)
                                    .map(|i| truth[i])
                                    .max()
                                    .unwrap();
                                assert_eq!(truth[action], best);
                            }
                        }
                    }
                }
            }
        }
    }
}
