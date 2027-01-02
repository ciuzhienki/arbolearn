use model::{Rule, Schedule, spend};

fn measure(i: usize, seed: u64, line: &str, config: &str, width: usize, replay: bool) {
    let parts: Vec<_> = line.split_whitespace().collect();
    assert_eq!(i, parts[0].parse().unwrap());
    let cliff = matches!(i % width, 0 | 1 | 6);
    let task = if cliff { Task::Cliff } else { Task::Bridge };
    let law = Law {
        task,
        level: parts[1].parse().unwrap(),
    };
    assert_eq!(law.level < 0., i % width >= 5);
    let bank: Vec<_> = (0..parts[2].len())
        .step_by(2)
        .map(|j| u8::from_str_radix(&parts[2][j..j + 2], 16).unwrap())
        .collect();
    let p = task.primitives();
    let k = p * task.live();
    assert_eq!(bank.len(), 8 * k);
    let permutation = orders(task, seed);
    println!("{line}");
    let mut witness = None;
    let mut run = |cap: usize, label: &str, id: usize, mode, rule| {
        let extra = if cap == 0 { 0 } else { k.div_ceil(cap) };
        let order = &permutation[id % 3];
        let mut costs = vec![0; k];
        let paid = spend(p, task.reset(), order, extra, (mode, rule), |s, t| {
            assert_eq!(costs[s], t);
            costs[s] += 1;
            bank[8 * s + t]
        });
        assert_eq!(costs.iter().sum::<usize>(), 2 * k + extra);
        let fit = paid.read(true);
        if replay {
            if cap == 0 {
                witness = Some(audit::Initial::new(p, task.reset(), &bank, &fit.repaired));
            }
            audit::verify(
                witness.as_ref(),
                order,
                (mode, rule),
                task.reset(),
                p,
                &bank,
                (&paid, &fit),
            );
        }
        let m = &paid.meter;
        print!(
            "{} {} {} {} {} {} {} {} ",
            paid.provisional,
            paid.scans,
            paid.checks,
            paid.probes,
            m.updates,
            m.tests,
            m.changes,
            m.assignments
        );
        report(&law, cap, label, id, &fit, &fit.repaired);
    };
    if width == 7 {
        run(0, "B", 0, Schedule::Fixed(0), Rule::Skip);
    }
    for (j, cap) in [4, 2].into_iter().enumerate() {
        if width == 5 {
            for id in 0..9 {
                run(cap, "F", id, Schedule::Fixed(id / 3), Rule::Skip);
            }
            continue;
        }
        let index = 4 * j + 2 * usize::from(!cliff);
        for (offset, label) in ["U", "F"].into_iter().enumerate() {
            let id = usize::from(config.as_bytes()[index + offset] - b'0');
            run(cap, label, id, Schedule::Fixed(id / 3), Rule::Skip);
        }
        for (mode, labels) in [
            (Schedule::Occupied, ["Oa", "Local", "Flip"]),
            (Schedule::Check, ["Both", "Watch", "WatchFlip"]),
        ] {
            for (rule, label) in [Rule::Skip, Rule::Local, Rule::Flip]
                .into_iter()
                .zip(labels)
            {
                run(cap, label, 2, mode, rule);
            }
        }
    }
}
