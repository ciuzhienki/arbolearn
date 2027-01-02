//! Run each complete decision, including the library's paired estimates.

mod grid;
mod root;

use arbolearn::rng::Rng;
use arbolearn_envs::{CliffWalking, FrozenLake};
use grid::{Grid, JOIN, PLAIN, Snapshot, Trial, WAVE, fit};
use root::{Decision, ResultRow, Visit, evaluate};
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    mem::size_of,
    time::Instant,
};

fn scores(d: &Decision) -> Vec<u64> {
    let mut bits = vec![
        d.best as u64,
        u64::from(d.full.ranked_before_final().unwrap()),
    ];
    bits.extend(d.full.slots().iter().map(|&i| i as u64));
    for outcome in [d.full.root(), &d.retained, &d.paired] {
        bits.extend([outcome.edges as u64, outcome.information_sets as u64]);
        for m in &outcome.policy {
            bits.extend([
                m.action as u64,
                u64::from(m.visits),
                m.mean.to_bits(),
                m.probability.to_bits(),
            ]);
        }
    }
    bits
}

fn report(v: &Visit) -> [i128; 16] {
    let r = v.row;
    let mut words = [
        v.arm as i128,
        i128::from(v.index),
        i128::from(v.seed),
        i128::from(r.reward),
        i128::from(r.starts),
        r.cell as i128,
        r.steps as i128,
        i128::from(r.done),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    words[8..12].copy_from_slice(&r.failures.map(i128::from));
    words[12..].copy_from_slice(&r.random.map(i128::from));
    words
}

fn check(a: &ResultRow, b: &ResultRow) {
    assert_eq!(a.visits, b.visits);
    assert_eq!(a.decision, b.decision);
    assert_eq!(
        a.decision.as_ref().map(scores),
        b.decision.as_ref().map(scores)
    );
}

fn compare<G: Grid>(
    root: &Snapshot<G>,
    policy: &[usize],
    episodes: u32,
    seed: u64,
    order: u64,
    out: &mut impl Write,
) {
    let run = |m| match m {
        PLAIN => evaluate::<G, PLAIN>(root, policy, episodes, seed),
        WAVE => evaluate::<G, WAVE>(root, policy, episodes, seed),
        JOIN => evaluate::<G, JOIN>(root, policy, episodes, seed),
        _ => unreachable!(),
    };
    let checked: [ResultRow; 3] = std::array::from_fn(run);
    check(&checked[PLAIN], &checked[WAVE]);
    check(&checked[PLAIN], &checked[JOIN]);
    let steps = checked.each_ref().map(|x| x.steps);
    assert_eq!(steps[PLAIN], steps[WAVE]);
    assert_eq!(
        steps[PLAIN].iter().sum::<usize>(),
        checked[0].visits.iter().map(|v| v.row.steps).sum::<usize>()
    );
    if episodes == 0 {
        assert_eq!(steps[PLAIN], steps[JOIN]);
    }
    let mut rng = Rng::new(order);
    let mut times = [[0; 3]; 5];
    for pass in &mut times {
        let mut schedule = [PLAIN, WAVE, JOIN];
        rng.shuffle(&mut schedule);
        for m in schedule {
            let start = Instant::now();
            let result = black_box(run(black_box(m)));
            pass[m] = start.elapsed().as_nanos();
            assert_eq!(result.steps, steps[m]);
            check(&checked[m], &result);
        }
    }
    let evidence = checked[0].decision.as_ref().map(scores).unwrap_or_default();
    let trials: Vec<_> = checked[0].visits.iter().map(report).collect();
    writeln!(out, "[{steps:?},{evidence:?},{trials:?},{times:?}]").unwrap();
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let cliff = fit(CliffWalking::slippery());
    let lake = fit(FrozenLake::default());
    let elapsed = start.elapsed().as_nanos();
    let sizes = [
        size_of::<Trial>(),
        size_of::<Visit>(),
        size_of::<CliffWalking>(),
        size_of::<FrozenLake>(),
    ];
    let training = CliffWalking::FIT + FrozenLake::FIT;
    writeln!(out, "[{cliff:?},{lake:?},{training},{elapsed},{sizes:?}]").unwrap();
    out.flush().unwrap();
    let mut roots = None;
    for line in io::stdin().lock().lines() {
        let input: Vec<u64> = line
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        match input[..] {
            [0, c1, c2, l1, l2] => {
                let c = Snapshot::new(CliffWalking::slippery(), c1, c2);
                let l = Snapshot::new(FrozenLake::default(), l1, l2);
                writeln!(out, "[{}, {}, {}, {}]", c.cell, c.walk, l.cell, l.walk).unwrap();
                roots = Some((c, l));
            }
            [1, task, budget, seed, order] => {
                let (c, l) = roots.as_ref().unwrap();
                let episodes = u32::try_from(budget).unwrap();
                assert!(matches!(episodes, 0 | 32 | 129));
                match task {
                    0 => compare(c, &cliff, episodes, seed, order, &mut out),
                    1 => compare(l, &lake, episodes, seed, order, &mut out),
                    _ => panic!("unknown task"),
                }
            }
            _ => panic!("invalid input"),
        }
        out.flush().unwrap();
    }
}

#[cfg(test)]
mod tests;
