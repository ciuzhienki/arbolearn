//! Separate timing of resident planning decisions, labels, and isolated device load.

use super::{
    C, Controls, Panel, adapter, csv, fixed,
    flat::Flat,
    gpu::{Gpu, Mode},
    height,
};
use std::{
    hint::black_box,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MODES: [Mode; 3] = [Mode::Serial, Mode::Waves, Mode::Block];

fn time_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

pub fn paired(p: &Panel, controls: &Controls, repeats: usize) {
    let key = &p.key;
    let lanes = p.starts.len();
    let t = &p.map.table;
    let table = adapter::pack(t);
    let (roots, config) = adapter::plan(&p.starts, p.budget);
    let start = Instant::now();
    let device = table.cuda(0);
    let mut base = device.prepare(&roots, config).unwrap();
    let prepare = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut interval = Gpu::new(t, &p.starts, p.budget);
    let allocation = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut f4 = Flat::new(t, &p.starts, p.budget, 4);
    let short = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut f8 = Flat::new(t, &p.starts, p.budget, 8);
    let long = start.elapsed().as_nanos();
    let storage = (p.budget + 1) * lanes * 36;
    let scratch = storage + lanes * (12 + 8 * (t.width + 2));
    println!(
        "layout {key} {} {storage} {scratch} {} {} {} {} {prepare} {allocation} {short} {long}",
        base.tree_bytes(),
        f4.bytes(),
        f8.bytes(),
        Flat::launches(),
        height(t, p.budget)
    );

    // Validate every node, including currency and actor changes, before using the timing.
    for mode in MODES {
        // No mode inherits a previous mode's completed node values or answers.
        let mut isolated = Gpu::new(t, &p.starts, p.budget);
        isolated.enqueue(C, mode);
        isolated.synchronize();
        let error = isolated.check(&controls.buffer);
        let action = isolated.actions();
        assert!(action.iter().all(|&a| a < t.width as u32));
        interval.enqueue(C, mode);
        assert_eq!(action, interval.actions());
        println!("check {key} {mode:?} {error:e}");
    }
    let mut answers = vec![Vec::new(); 6];
    for (method, slots) in answers.iter_mut().enumerate() {
        *slots = match method {
            0 => base
                .run_actions()
                .unwrap()
                .iter()
                .map(|&a| u32::try_from(a).unwrap())
                .collect(),
            1..=3 => {
                interval.enqueue(C, MODES[method - 1]);
                interval.actions()
            }
            4 => f4.run(),
            _ => f8.run(),
        };
        let control = [2, 3, 3, 3, 4, 5][method];
        assert_eq!(slots.len(), lanes);
        let mut flips = 0;
        for (i, &pick) in slots.iter().enumerate() {
            assert!((pick as usize) < t.width);
            let original = controls.cpu[control][i];
            if pick != original {
                flips += 1;
                if control == 3 {
                    let prob = &controls.buffer.policies;
                    assert!(
                        prob[original as usize * lanes + i] - prob[pick as usize * lanes + i]
                            <= 1e-11
                    );
                } else if control != 2 {
                    panic!("flat replay changed a decision");
                }
            }
        }
        println!("answer {key} {method} {flips} {}", csv(slots));
        // All changes are recorded. The reader blocks speed claims on disagreement.
    }
    let (name, strong) = fixed::selected(t.width, config);
    let mut fixed = (name != "T16").then(|| device.prepare(&roots, strong).unwrap());
    let tuned = fixed.as_mut().map(|engine| {
        let reference = engine.run_actions().unwrap();
        let actions: Vec<u32> = reference
            .iter()
            .map(|&a| u32::try_from(a).unwrap())
            .collect();
        assert_eq!(actions.len(), lanes);
        assert!(actions.iter().all(|&a| (a as usize) < t.width));
        let flips = actions
            .iter()
            .zip(&controls.tuned)
            .filter(|(a, b)| a != b)
            .count();
        println!("answer {key} 10 {flips} {}", csv(&actions));
        reference
    });
    // Two opposite orders per pair. No work survives from one search to the next.
    let mut order: Vec<usize> = (0..10 + usize::from(tuned.is_some())).collect();
    let mut rng = arbolearn::rng::Rng::new(u64::from(p.starts[0].1) + 0x7342fe3b00000000);
    for group in 0..=repeats {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.index(i + 1).unwrap());
        }
        for pass in 0..2 {
            for (j, &method) in order.iter().enumerate() {
                let start = Instant::now();
                let selected = match method {
                    0 => {
                        let row = base.run_actions().unwrap();
                        let ns = start.elapsed().as_nanos();
                        assert!(
                            row.iter()
                                .copied()
                                .eq(answers[0].iter().copied().map(i64::from))
                        );
                        ns
                    }
                    10 => {
                        let row = fixed.as_mut().unwrap().run_actions().unwrap();
                        let ns = start.elapsed().as_nanos();
                        assert_eq!(&row, tuned.as_ref().unwrap());
                        ns
                    }
                    1..=5 => {
                        let row = match method {
                            4 => f4.run(),
                            5 => f8.run(),
                            _ => {
                                interval.enqueue(C, MODES[method - 1]);
                                interval.actions()
                            }
                        };
                        let ns = start.elapsed().as_nanos();
                        assert_eq!(answers[method], row);
                        ns
                    }
                    6 => {
                        let row = base.run_columns().unwrap();
                        let ns = start.elapsed().as_nanos();
                        assert!(
                            row.action
                                .iter()
                                .copied()
                                .eq(answers[0].iter().copied().map(i64::from))
                        );
                        assert!(
                            row.visits
                                .chunks_exact(t.width)
                                .all(|a| a.iter().sum::<u32>() as usize == p.budget)
                        );
                        black_box(row);
                        ns
                    }
                    _ => {
                        interval.enqueue(C, MODES[method - 7]);
                        let result = interval.read();
                        let ns = start.elapsed().as_nanos();
                        assert_eq!(result.len(), lanes * (t.width + 2));
                        let reference = controls
                            .buffer
                            .policies
                            .iter()
                            .chain(&controls.buffer.values[..lanes]);
                        assert!(
                            result
                                .iter()
                                .zip(reference)
                                .all(|(a, b)| (a - b).abs() <= 1e-10)
                        );
                        black_box(result);
                        ns
                    }
                };
                println!("clock {key} {group} {pass} {j} {method} {selected}");
            }
            order.reverse();
        }
    }
}

fn sustain<T: Copy + Into<i64> + std::fmt::Debug + PartialEq>(
    p: &Panel,
    name: &str,
    mut run: impl FnMut() -> Vec<T>,
) {
    let answers = run();
    assert_eq!(answers.len(), p.starts.len());
    println!(
        "profile {} {name} {}",
        p.key,
        csv(&answers.iter().map(|&x| x.into()).collect::<Vec<i64>>())
    );
    let mut batches = 0usize;
    let start = time_ns();
    let start_clock = Instant::now();
    while start_clock.elapsed() < Duration::from_millis(2600) {
        assert_eq!(answers, run());
        batches += 1;
    }
    println!(
        "load {} {name} {batches} {start} {} {}",
        p.key,
        time_ns(),
        start_clock.elapsed().as_nanos()
    );
}

// A fresh process holds only one planner. Measure memory and utilization here.
pub fn profile(p: &Panel, name: &str) {
    let t = &p.map.table;
    match name {
        "tracking" | "fixed" => {
            let table = adapter::pack(t);
            let (roots, config) = adapter::plan(&p.starts, p.budget);
            let config = if name == "fixed" {
                fixed::selected(t.width, config).1
            } else {
                config
            };
            let device = table.cuda(0);
            let mut batch = device.prepare(&roots, config).unwrap();
            sustain(p, name, || batch.run_actions().unwrap());
        }
        "f4" | "f8" => {
            let depth = if name == "f4" { 4 } else { 8 };
            let mut flat = Flat::new(t, &p.starts, p.budget, depth);
            sustain(p, name, || flat.run());
        }
        _ => {
            let mode = match name {
                "serial" => Mode::Serial,
                "waves" => Mode::Waves,
                "block" => Mode::Block,
                _ => panic!("unknown profile"),
            };
            let mut interval = Gpu::new(t, &p.starts, p.budget);
            sustain(p, name, || {
                interval.enqueue(C, mode);
                interval.actions()
            });
        }
    }
}
