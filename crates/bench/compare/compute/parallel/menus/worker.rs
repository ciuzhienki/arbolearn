//! Compare the same public observation client against two device libraries.
mod inputs;
use arbolearn::{
    rl::planning::{Play, Target},
    rng::Rng,
    root::{PriorUpdate, Rule},
};
use inputs::{CASES, Input, View};
use std::io::{self, BufRead};

type Digest = (Vec<u64>, Vec<Rng>);

mod x {
    use left as d;
    include!("adapter.rs");
}
mod y {
    use right as d;
    include!("adapter.rs");
}

fn checksum(words: impl IntoIterator<Item = u64>) -> u64 {
    words
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .fold(0xcbf29ce484222325, |s, b| {
            (s ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

// Hash support in physical slot order. The offline reader rebuilds all masks.
fn geometry(task: &Input) -> u64 {
    checksum(task.rows.iter().flat_map(|obs| {
        let mut legal = 0_u64;
        let mut zero = 0_u64;
        for (j, edge) in task.table[obs.state].iter().enumerate() {
            if let Some(move_) = edge {
                legal |= 1 << j;
                if move_.weight == 0. {
                    zero |= 1 << j;
                }
            }
        }
        let visible = obs.actions.iter().fold(0u64, |m, a| m | (1 << a));
        [obs.state as u64, legal, zero, visible]
    }))
}

fn compare(a: &Digest, b: &Digest) {
    assert_eq!(a.0.len(), b.0.len());
    assert!(a.0 == b.0, "decision or report changed");
    assert_eq!(a.1, b.1);
}

fn check(mut task: Input) {
    macro_rules! pair {
        ($old:expr,$new:expr) => {{
            let old = $old;
            let new = $new;
            let mut a = old.planner(x::config(&task));
            let mut b = new.planner(y::config(&task));
            for play in [Play::Recommended, Play::Improved, Play::Mode] {
                a.play = play;
                b.play = play;
                let expected = x::inspect(&mut a, &task);
                compare(&expected, &y::inspect(&mut b, &task));
                for row in &mut task.rows {
                    row.actions.reverse();
                }
                compare(&expected, &x::inspect(&mut a, &task));
                compare(&expected, &y::inspect(&mut b, &task));
            }
        }};
    }
    let a = x::table(&task);
    let b = y::table(&task);
    let old = x::explicit(&a, &task);
    assert_eq!(old, y::explicit(&b, &task));
    assert_eq!(old, x::inspect(&mut a.planner(x::config(&task)), &task).0);
    pair!(a.to_f32().unwrap(), b.to_f32().unwrap());
    pair!(
        a.to_f32().unwrap().with_compensated_backups(),
        b.to_f32().unwrap().with_compensated_backups()
    );
    pair!(a, b);
}

fn tests() {
    for (i, name) in CASES.into_iter().enumerate() {
        let mut task = Input::new(name, if i % 2 == 0 { 2 } else { 11 }, 43 + i as u64);
        if !matches!(name, "sr" | "su" | "sp" | "mr") {
            task.rows.truncate(5);
            task.streams.truncate(5);
        }
        check(task);
    }
    for scale in [0., f64::EPSILON, 0.875] {
        let mut trial = Input::new("sr", 17, 77);
        trial.noise = scale;
        trial.rows.truncate(8);
        trial.streams.truncate(8);
        for row in &mut trial.rows {
            row.state = 0;
            row.actions.clone_from(
                &trial.table[0]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| v.as_ref().map(|_| i))
                    .collect(),
            );
        }
        let last = trial.table.len() - 1;
        trial.table[last].fill_with(|| None);
        x::rejected(&trial);
        y::rejected(&trial);
        for e in trial.table[0].iter_mut().flatten() {
            e.weight = -0.;
        }
        check(trial);
    }
    let mut trial = Input::new("sr", 2, 101);
    trial.chance_child = true;
    trial.rows.truncate(8);
    trial.streams.truncate(8);
    let actions = trial.rows[0].actions.clone();
    for r in &mut trial.rows {
        r.state = 0;
        r.actions.clone_from(&actions);
    }
    // Place adjacent weights across the two-candidate cutoff. Their logarithms can tie after normalization even when the priors are distinct.
    for (i, e) in trial.table[0].iter_mut().flatten().enumerate() {
        e.child = 1;
        e.weight = match i {
            0 => 1e10,
            1..=3 => f64::from_bits(1000f64.to_bits() + i as u64 - 1),
            _ => 1.,
        };
    }
    for e in trial.table[1].iter_mut().flatten() {
        e.child = 0;
    }
    let a = x::table(&trial);
    let b = y::table(&trial);
    for target in [
        Target::Weighted(Rule::EpsilonGreedy(0.5)),
        Target::Prior(PriorUpdate::new(0.75)),
    ] {
        let mut left = a.planner(x::config(&trial)).with_target(target);
        let mut right = b.planner(y::config(&trial)).with_target(target);
        left.play = Play::Improved;
        right.play = Play::Improved;
        compare(
            &x::inspect(&mut left, &trial),
            &y::inspect(&mut right, &trial),
        );
    }
    trial.budget = 17;
    check(trial);
    let mut only = Input::new("sr", 2, 2);
    for row in &mut only.rows {
        row.actions.retain(|&a| a == 2 + 3 * row.state);
    }
    for (state, row) in only.table.iter_mut().enumerate() {
        for (a, slot) in row.iter_mut().enumerate() {
            if a != 2 + 3 * state {
                *slot = None;
            }
        }
    }
    check(only);
    println!("checked 17 menus, terminal cases, chance, targets and forced actions");
}

fn clocks(
    a: &mut left::Planner<'_>,
    b: &mut right::Planner<'_>,
    task: &Input,
    repetitions: usize,
    pattern: u64,
) {
    for play in [a.play, b.play] {
        assert_eq!(play, Play::Recommended);
    }
    assert_eq!([a.target, b.target], [Target::Improved; 2]);
    let (first, expected) = x::call(a, task);
    let (second, opposite) = y::call(b, task);
    assert!(expected == opposite);
    let mut times = vec![first, second];
    for block in 0..repetitions {
        let invert = ((pattern >> (block / 2)) ^ block as u64) & 1 != 0;
        // Each half starts with a charged transition so the next call follows the same source. Reverse roles in the second block.
        for arm in b"XXYYXXXXXYYYYYYXXY".iter().copied() {
            let (n, out) = if (arm == b'X') != invert {
                x::call(a, task)
            } else {
                y::call(b, task)
            };
            assert!(out == expected && n > 0);
            times.push(n);
        }
    }
    let after = x::inspect(a, task);
    compare(&after, &y::inspect(b, task));
    assert!(after.0 == expected);
    let rng = checksum(
        after
            .1
            .into_iter()
            .flat_map(|mut r| [r.next_u64(), r.next_u64()]),
    );
    print!(" {} {:016x} {rng:016x}", expected.len(), checksum(expected));
    for t in times {
        print!(" {t}");
    }
    println!();
}

fn run(name: &str, budget: u32, seed: u64, reps: usize, pattern: u64) {
    let task = Input::new(name, budget, seed);
    assert!(matches!(budget, 2 | 32) && (2..=32).contains(&reps) && reps % 2 == 0);
    print!(" {:016x}", geometry(&task));
    let a = x::table(&task);
    let b = y::table(&task);
    macro_rules! execute {
        ($a:expr,$b:expr) => {
            clocks(
                &mut $a.planner(x::config(&task)),
                &mut $b.planner(y::config(&task)),
                &task,
                reps,
                pattern,
            )
        };
    }
    if task.single {
        execute!(a.to_f32().unwrap(), b.to_f32().unwrap())
    } else {
        execute!(a, b)
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--check"] {
        return tests();
    }
    if let [op, seed] = &args[..]
        && op == "--shapes"
    {
        let seed = seed.parse().unwrap();
        for name in CASES {
            println!("{name} {:016x}", geometry(&Input::new(name, 32, seed)));
        }
        return;
    }
    assert_eq!(args, ["--panel"]);
    for line in io::stdin().lock().lines() {
        let request = line.unwrap();
        let [name, b, s, n, o]: [&str; 5] = request
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        print!("{request}");
        run(
            name,
            b.parse().unwrap(),
            s.parse().unwrap(),
            n.parse().unwrap(),
            o.parse().unwrap(),
        );
    }
}
