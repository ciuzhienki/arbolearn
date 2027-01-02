// Report the common allocation ledger before each fitted readout.

use model::{Paid, Schedule, spend};

fn emit(law: &Law, tag: (usize, &str, usize), paid: &Paid, fit: &Plan, raw: bool) {
    print!(
        "{} {} {} {} ",
        paid.provisional, paid.scans, paid.checks, paid.probes
    );
    report(
        law,
        tag.0,
        tag.1,
        tag.2,
        fit,
        if raw { &fit.raw } else { &fit.repaired },
    );
}

fn measure(i: usize, seed: u64, line: &str, config: &str, width: usize) {
    let parts: Vec<_> = line.split_whitespace().collect();
    assert_eq!(i, parts[0].parse().unwrap());
    let task = if i % width < 2 {
        Task::Cliff
    } else {
        Task::Bridge
    };
    let law = Law {
        task,
        level: parts[1].parse().unwrap(),
    };
    assert_eq!(law.level < 0., i % width == 5);
    let bank: Vec<_> = (0..parts[2].len())
        .step_by(2)
        .map(|j| u8::from_str_radix(&parts[2][j..j + 2], 16).unwrap())
        .collect();
    let p = task.primitives();
    let k = p * task.live();
    assert_eq!(bank.len(), 8 * k);
    let orders = orders(task, seed);
    let calibrate = |ord: usize, extra, mode| {
        spend(p, task.reset(), &orders[ord], extra, mode, |s, t| {
            bank[8 * s + t]
        })
    };
    println!("{line}");
    if width == 6 {
        let base = calibrate(0, 0, Schedule::Fixed(0));
        emit(&law, (0, "B", 0), &base, &base.read(false), false);
    }
    for (j, cap) in [4, 2].into_iter().enumerate() {
        let extra = k.div_ceil(cap);
        if width == 5 {
            for id in 0..9 {
                let x = calibrate(id % 3, extra, Schedule::Fixed(id / 3));
                emit(&law, (cap, "F", id), &x, &x.read(false), false);
                emit(&law, (cap, "Fa", id), &x, &x.read(true), false);
            }
            continue;
        }
        let u = usize::from(config.as_bytes()[2 * j] - b'0');
        let f = usize::from(config.as_bytes()[2 * j + 1] - b'0');
        for (ord, mode, base, anchored) in [
            (u, Schedule::Fixed(0), "U", "Ua"),
            (f, Schedule::Fixed(f / 3), "F", "Fa"),
            (u, Schedule::Graph, "A", "Aa"),
            (u, Schedule::Occupied, "O", "Oa"),
            (u, Schedule::Menu, "Menu", "Anchor"),
            (u, Schedule::Check, "Check", "Both"),
        ] {
            let x = calibrate(ord % 3, extra, mode);
            emit(&law, (cap, base, ord), &x, &x.read(false), false);
            let adjusted = x.read(true);
            emit(&law, (cap, anchored, ord), &x, &adjusted, false);
            if mode == Schedule::Check {
                emit(&law, (cap, "Raw", ord), &x, &adjusted, true);
            }
        }
        let x = calibrate(u, extra, Schedule::Wide);
        emit(&law, (cap, "Wide", u), &x, &x.read(true), false);
    }
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let seed: u64 = args[1].parse().unwrap();
    let count: usize = args[2].parse().unwrap();
    let width = if args[3] == "select" { 5 } else { 6 };
    let mut input = io::stdin().lock().lines();
    for i in 0..count * width {
        let key = seed ^ ((i as u64) << 1);
        let line = if args[4] == "generate" {
            bank(i, key, width)
        } else {
            input.next().unwrap().unwrap()
        };
        measure(i, key ^ 1, &line, &args[3], width);
    }
}
