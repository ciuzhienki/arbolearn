//! Replan using only primitive actions from the same frozen 75% records.

include!("modules.rs");

use std::{
    io::{self, BufRead},
    time::{Duration, Instant},
};
use task::{Law, Step, Task};

include!("models.rs");
include!("flow.rs");

fn primitives(rows: &Model) -> Vec<Vec<evidence::Counts>> {
    let (menus, rest) = rows.as_chunks::<5>();
    assert!(rest.is_empty());
    menus
        .iter()
        .map(|menu| {
            assert!(menu[3].is_empty() && menu[4].is_empty());
            menu[..3]
                .iter()
                .map(|bins| {
                    let mut action = evidence::Counts::default();
                    for &(event, n) in bins {
                        assert_eq!(event.length, 1);
                        for _ in 0..n {
                            action.add(Step {
                                dest: event.to,
                                duration: 1,
                                fell: event.fall,
                            });
                        }
                    }
                    action
                })
                .collect()
        })
        .collect()
}

fn main() {
    let mut setup = vec![];
    let mut elapsed = Duration::ZERO;
    let mut level = None;
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split(',').collect();
        match fields[0] {
            "case" => {
                assert!(level.is_none());
                level = Some(fields[4].parse::<f64>().unwrap());
            }
            "setup" => setup = decode(fields[1], 18, false),
            "evidence" => {
                assert_eq!(fields[1], "75");
                let views: Vec<_> = fields[2..5]
                    .iter()
                    .enumerate()
                    .map(|(i, s)| decode(s, 18, i == 0))
                    .collect();
                let mut observations = merge(&views, &[1, 2]);
                // Keep every accepted primitive, including the steps of complete skills.
                for menu in observations.as_chunks_mut::<5>().0 {
                    menu[3].clear();
                }
                let (a, b) = (primitives(&setup), primitives(&observations));
                let start = Instant::now();
                let [_, actions] = evidence::pooled(&a, &b);
                elapsed += start.elapsed();
                let [_, independent] = decide(&setup, &observations);
                let policy: Vec<_> = actions.iter().map(|&x| x as u8).collect();
                assert!(policy.iter().all(|&x| x < 3));
                assert!(
                    independent
                        .bytes()
                        .map(|x| x - b'0')
                        .eq(policy.iter().copied())
                );
                let law = Law {
                    task: Task::Bridge,
                    level: level.take().unwrap(),
                };
                let scores = score::evaluate(&law, &actions);
                let check = forward(false, law.level, &policy);
                for (x, y) in scores.into_iter().zip(check) {
                    assert!((x - y).abs() < 1e-8);
                }
                println!("{}", scores.map(|x| format!("{x:.12}")).join(","));
            }
            _ => panic!("unexpected input"),
        }
    }
    assert!(level.is_none());
    eprintln!(
        "Primitive backups for both preferences took {:.6} seconds.",
        elapsed.as_secs_f64()
    );
}
