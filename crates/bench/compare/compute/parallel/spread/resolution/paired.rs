//! Interleave short calls and switch search and projection independently.
//! Compile as a second binary in the exact same comparison crate.

#[path = "spread/tasks.rs"]
mod tasks;
#[path = "spread/words.rs"]
mod words;

use arbolearn::root::Rule;
use arbolearn_device::cuda::choice;
use std::{
    io::{self, BufRead},
    time::Instant,
};
use tasks::Batch;
use words::{Words, checksum, equal};

type Grid = [u32; 5];
type Call<T> = (u128, Grid, Grid, T);

fn schedules(token: u32, fresh: bool) -> (u32, u32) {
    match token {
        0 => (0, 0),
        1 if fresh => (64, 0),
        1 => (0, 0),
        32 if fresh => (0, 64),
        32 => (32, 32),
        4 => (4, 4),
        63 | 64 => (64, 64),
        _ => panic!("unknown arm"),
    }
}

fn time<T: Words>(
    case: &str,
    task: &str,
    repeats: usize,
    arms: &[u32],
    mut op: impl FnMut(u32) -> Call<T>,
) {
    let mut expected: Option<Vec<u64>> = None;
    let mut signature = 0;
    for (index, &id) in [64, 0].iter().chain(arms).enumerate() {
        let (search, labels) = schedules(id, task == "fresh");
        let mut outputs = Vec::with_capacity(repeats);
        for _ in 0..if index < 2 { 1 } else { repeats } {
            choice::choose(search);
            outputs.push(op(labels));
        }
        let (_, first, second, _) = outputs[0];
        let mut times = Vec::with_capacity(outputs.len());
        for (ns, x, y, value) in outputs {
            assert_eq!((x, y), (first, second));
            let bits = value.words();
            if let Some(reference) = &expected {
                equal(&bits, reference, case);
            } else {
                signature = checksum(&bits);
                expected = Some(bits);
            }
            times.push(ns.to_string());
        }
        if let Some(position) = index.checked_sub(2) {
            let dims = |s: Grid| s.map(|n| n.to_string()).join(",");
            println!(
                "{case}\t{task}\t{position}\t{id}\t{}\t{}\t{}\t{signature:016x}\t{}",
                dims(first),
                dims(second),
                expected.as_ref().unwrap().len(),
                times.join(",")
            );
        }
    }
}

fn main() {
    println!("case\ttask\tindex\tarm\ttree\tread\twords\tchecksum\tns");
    for line in io::stdin().lock().lines() {
        let text = line.unwrap();
        let parts: Vec<_> = text.split_whitespace().collect();
        let [
            name,
            task,
            seed,
            n,
            a,
            b,
            precision,
            pattern,
            order,
            repeats,
        ] = parts.as_slice()
        else {
            panic!("{text}")
        };
        let batch = Batch::new(
            seed.parse().unwrap(),
            n.parse().unwrap(),
            a.parse().unwrap(),
            b.parse().unwrap(),
            precision,
            pattern,
        );
        let roots = &batch.roots;
        let config = batch.config;
        assert_eq!(
            batch.priors.len(),
            roots.len() * a.parse::<usize>().unwrap()
        );
        assert!(!batch.stones || config.budget == 1024);
        let repeats = repeats.parse::<usize>().unwrap();
        let arms: Vec<_> = order.split(',').map(|s| s.parse().unwrap()).collect();
        macro_rules! run {
            ($table:expr) => {{
                if *task == "play" {
                    let device = $table.cuda(0);
                    let mut plan = device.prepare(roots, config).unwrap();
                    time(name, task, repeats, &arms, |_| {
                        let start = Instant::now();
                        let result = plan.run_actions().unwrap();
                        (
                            start.elapsed().as_nanos(),
                            choice::dimensions(),
                            [0; 5],
                            result,
                        )
                    });
                } else {
                    assert_eq!(*task, "fresh");
                    time(name, task, repeats, &arms, |read| {
                        let start = Instant::now();
                        let mut forest = $table.cuda(0).search_forest(roots, config).unwrap();
                        let tree = choice::dimensions();
                        choice::choose(read);
                        let result = forest.targets(Rule::GREEDY, Rule::Visits).unwrap();
                        drop(forest);
                        (
                            start.elapsed().as_nanos(),
                            tree,
                            choice::dimensions(),
                            result,
                        )
                    });
                }
            }};
        }
        if batch.single {
            let table = batch.table.to_f32().unwrap();
            run!(table);
        } else {
            run!(batch.table);
        }
    }
}
