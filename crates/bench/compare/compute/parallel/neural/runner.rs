//! The paired benchmark shares a resident model. Profiles use fresh processes.

use crate::{
    C, Panel, Reference, adapter, csv,
    device::{Device, Mode},
    fixed,
    flat::Flat,
    measured,
    model::Model,
    one,
};
use arbolearn::rng::Rng;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODES: [Mode; 6] = [
    Mode::Credit,
    Mode::Depth,
    Mode::Tree,
    Mode::Unique,
    Mode::Table,
    Mode::Cached,
];
const NAMES: [&str; 14] = [
    "credit",
    "depth",
    "tree",
    "unique",
    "table",
    "cached",
    "one",
    "lookup",
    "t16",
    "t4",
    "f4",
    "f8",
    "successors",
    "refill",
];

fn time_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

fn sustain<T: Copy + Into<i64> + PartialEq + std::fmt::Debug>(
    p: &Panel,
    name: &str,
    mut launch: impl FnMut() -> Vec<T>,
) {
    let expect = launch();
    assert_eq!(expect.len(), p.starts.len());
    let a: Vec<i64> = expect.iter().map(|&v| v.into()).collect();
    println!("profile {} {name} {}", p.name, csv(&a));
    let start = time_ns();
    let clock = Instant::now();
    let mut trials = 0usize;
    while clock.elapsed() < Duration::from_millis(2600) {
        assert_eq!(expect, launch());
        trials += 1;
    }
    println!(
        "load {} {name} {trials} {start} {} {}",
        p.name,
        time_ns(),
        clock.elapsed().as_nanos()
    );
}

pub fn profile(p: &Panel, m: &Model, name: &str) {
    let index = NAMES.iter().position(|&n| n == name).unwrap();
    let t = &p.map.table;
    match index {
        0..=5 => {
            let mut g = Device::new(t, &p.starts, p.budget, m, &p.features);
            if index == 5 {
                g.precompute();
            }
            sustain(p, name, || g.run(C, MODES[index]));
        }
        6 | 7 | 12 | 13 => {
            let mut planner = one::Planner::new(t, &p.starts, m, &p.features);
            if index == 12 {
                sustain(p, name, || planner.unique());
            } else if index == 13 {
                sustain(p, name, || planner.refill());
            } else if index == 7 {
                planner.precompute();
                sustain(p, name, || planner.cached());
            } else {
                sustain(p, name, || planner.run());
            }
        }
        8 | 9 => {
            let packed = adapter::pack(t);
            let (roots, cfg) = adapter::plan(&p.starts, p.budget);
            let config = if index == 8 {
                cfg
            } else {
                fixed::selected(32, cfg).1
            };
            let table = packed.cuda(0);
            let mut planner = table.prepare(&roots, config).unwrap();
            sustain(p, name, || planner.run_actions().unwrap());
        }
        _ => {
            let mut flat = Flat::new(t, &p.starts, p.budget, if index == 10 { 4 } else { 8 });
            sustain(p, name, || flat.run());
        }
    }
}

pub fn paired(p: &Panel, m: &Model, reference: &Reference, groups: usize, load_ns: u128) {
    let key = &p.name;
    let t = &p.map.table;
    let starts = &p.starts;
    let (mut d, init) = measured(|| {
        let d = Device::new(t, starts, p.budget, m, &p.features);
        d.ready_inputs();
        d
    });
    let (mut single, prep) = measured(|| {
        let single = one::Planner::new(t, starts, m, &p.features);
        single.ready_inputs();
        single
    });
    let w = m.packed();
    let x = p.features.clone();
    let (_, upload) = measured(|| Device::upload(w, x));
    println!("startup {key} {load_ns} {upload}");
    let packed = adapter::pack(t);
    let (roots, cfg) = adapter::plan(starts, p.budget);
    let (_, c) = fixed::selected(32, cfg);
    let table = packed.cuda(0);
    let mut a = table.prepare(&roots, cfg).unwrap();
    let mut b = table.prepare(&roots, c).unwrap();
    let mut short = Flat::new(t, starts, p.budget, 4);
    let mut long = Flat::new(t, starts, p.budget, 8);
    println!(
        "workspace {key} {} {} {} {} {} {} {} {init} {prep}",
        d.bytes(),
        single.bytes(),
        a.tree_bytes(),
        b.tree_bytes(),
        short.bytes(),
        long.bytes(),
        Flat::launches()
    );
    let convert = |a: Vec<i64>| {
        a.into_iter()
            .map(|v| u32::try_from(v).unwrap())
            .collect::<Vec<_>>()
    };
    let mut answers = Vec::new();
    for (i, &mode) in MODES.iter().enumerate() {
        if mode == Mode::Cached {
            d.poison_cached();
        } else {
            d.poison();
        }
        let actions = d.run(C, mode);
        let (nodes, out) = d.check(&reference.buffer, &actions);
        let values = d.check_model(t);
        println!(
            "error {key} {i} {} {values:e} {nodes:e} {out:e}",
            mode.launches(p.budget, p.depth)
        );
        assert!(values <= 1e-6 && nodes <= 1e-5 && out <= 1e-4);
        answers.push(actions);
    }
    d.poison();
    d.precompute();
    assert_eq!(d.run(C, Mode::Cached), answers[5]);
    assert!(d.check_model(t) <= 1e-6);
    for i in 6..8 {
        single.poison_all();
        let actions = if i == 6 {
            single.run()
        } else {
            single.precompute();
            single.cached()
        };
        let error = single.check(t, starts);
        println!("error {key} {i} 1 {error:e} 0 0");
        assert!(error <= 1e-6);
        answers.push(actions);
    }
    answers.extend([
        convert(a.run_actions().unwrap()),
        convert(b.run_actions().unwrap()),
        short.run(),
        long.run(),
    ]);
    for i in [12, 13] {
        single.poison_all();
        let actions = if i == 12 {
            let a = single.unique();
            single.check_unfilled();
            a
        } else {
            single.refill()
        };
        let error = single.check(t, starts);
        println!("error {key} {i} 2 {error:e} 0 0");
        assert!(error <= 1e-6);
        answers.push(actions);
    }
    // The epoch-based state buffer must not invalidate the full cache.
    single.poison();
    assert_eq!(single.unique(), answers[12]);
    assert_eq!(single.cached(), answers[7]);
    for (i, actual) in answers.iter().enumerate() {
        let expected = &reference.decisions[[0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 1, 1][i]];
        assert_eq!(actual.len(), starts.len());
        assert!(actual.iter().all(|&a| a < 32));
        let flips = actual.iter().zip(expected).filter(|(l, r)| l != r).count();
        println!("answer {key} {i} {flips} {}", csv(actual));
    }
    let mut order: Vec<usize> = (0..NAMES.len() + 2).collect();
    let mut rng = Rng::new(
        u64::from(starts[0].1)
            + 0xe834b2ee00000000
            + ((p.budget as u64) << 44)
            + ((starts.len() as u64) << 32),
    );
    for group in 0..=groups {
        for j in (1..order.len()).rev() {
            order.swap(j, rng.index(j + 1).unwrap());
        }
        for pass in 0..2 {
            for (j, &i) in order.iter().enumerate() {
                if i >= 14 {
                    let (_, ns) = measured(|| {
                        if i == 14 {
                            d.precompute()
                        } else {
                            single.precompute()
                        }
                    });
                    println!("clock {key} {group} {pass} {j} {i} {ns}");
                    continue;
                }
                let (row, ns) = match i {
                    0..=5 => measured(|| d.run(C, MODES[i])),
                    6 => measured(|| single.run()),
                    7 => measured(|| single.cached()),
                    8 | 9 => {
                        let (row, elapsed) = measured(|| {
                            if i == 8 {
                                a.run_actions().unwrap()
                            } else {
                                b.run_actions().unwrap()
                            }
                        });
                        (convert(row), elapsed)
                    }
                    10 => measured(|| short.run()),
                    11 => measured(|| long.run()),
                    12 => measured(|| single.unique()),
                    _ => measured(|| single.refill()),
                };
                assert_eq!(row, answers[i]);
                println!("clock {key} {group} {pass} {j} {i} {ns}");
            }
            order.reverse();
        }
    }
}
