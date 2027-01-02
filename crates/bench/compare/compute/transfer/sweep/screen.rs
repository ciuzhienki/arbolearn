//! Paired timing on three schedules, including local scheduling data.

use crate::rl::mdp::{self, Branch, Error, Mdp, Solution};
use crate::root::Rule;
use std::{hint::black_box, time::Instant};

mod check;
include!("models.rs");

const TOL: f64 = 1e-10;
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 2, 0],
    [0, 2, 1],
    [2, 0, 1],
    [1, 0, 2],
];

fn step(j: usize, x: f64) -> Vec<Branch> {
    vec![Branch::new(1., j, x)]
}

fn connected(n: usize, linked: bool) -> Result<Mdp, Error> {
    let mut rows = Vec::new();
    for i in 0..n {
        let best = if i + 1 == n {
            step(i, 0.01)
        } else {
            step(n, 1.)
        };
        rows.push(vec![
            best,
            if linked {
                step((i + 1) % n, -5.)
            } else {
                vec![]
            },
        ]);
    }
    rows.push(vec![vec![], vec![]]);
    Mdp::new(0, rows)
}

fn compare(game: &Mdp, gamma: f64, tol: f64, limit: usize) -> Result<Solution, Error> {
    let baseline = game.value_iteration(gamma, tol, limit);
    let candidate = game.sparse::<false>(gamma, tol, limit).map(|p| p.0);
    assert_eq!(baseline, candidate);
    if let (Ok(a), Ok(b)) = (&baseline, &candidate) {
        assert_eq!(a.residual.to_bits(), b.residual.to_bits());
        assert!(
            a.values
                .iter()
                .zip(&b.values)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
    baseline
}

fn time(game: &Mdp, gamma: f64, limit: usize, repeats: usize, kind: usize) -> Result<u128, Error> {
    let start = Instant::now();
    for _ in 0..repeats {
        let env = black_box(game);
        match kind {
            0 => {
                black_box(env.value_iteration(gamma, TOL, limit)?);
            }
            1 => {
                black_box(env.sparse::<false>(gamma, TOL, limit)?);
            }
            _ => {
                black_box(env.topological_iteration(gamma, TOL, limit, Rule::Argmax, None)?);
            }
        }
    }
    Ok(start.elapsed().as_nanos())
}

fn measure(name: &str, model: Mdp, gamma: f64, fanout: usize) -> Result<(), Error> {
    let live = (0..model.states())
        .filter(|&i| !model.legal(i).unwrap().is_empty())
        .count();
    for limit in [1, 4, 4096] {
        let base = compare(&model, gamma, TOL, limit)?;
        let (candidate, w) = model.sparse::<true>(gamma, TOL, limit)?;
        assert_eq!(candidate, base);
        let topo = model.topological_iteration(gamma, TOL, limit, Rule::Argmax, None)?;
        let gap = base
            .values
            .iter()
            .zip(topo.policy.source.continuation())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        if limit == 4096 {
            assert!(base.residual <= TOL && topo.residual <= TOL);
            assert!(
                gap <= if gamma == 1. {
                    0.
                } else {
                    2. * TOL / (1. - gamma)
                }
            );
        }
        let repeats = (32768 / (live * fanout * limit)).max(1);
        let meta = format!(
            "{name}\t{live}\t{limit}\t{repeats}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            base.sweeps,
            base.residual,
            live * (base.sweeps + 1),
            live * w.dense + w.active,
            topo.backups,
            gap,
            w.parents,
            w.scratch,
            w.packed,
            topo.largest
        );
        for i in 0..12 {
            let mut ns = [0; 3];
            for k in ORDERS[i % 6] {
                ns[k] = time(&model, gamma, limit, repeats, k)?;
            }
            println!("{meta}\t{i}\t{}\t{}\t{}", ns[0], ns[1], ns[2]);
        }
    }
    Ok(())
}

pub(super) fn run() -> Result<(), Error> {
    check::check()?;
    if std::env::args().nth(1).as_deref() == Some("--check") {
        return Ok(());
    }
    measure("chain128", chain(128, 0.)?, 1., 1)?;
    measure("chain512", chain(512, 0.)?, 1., 1)?;
    measure("retry", chain(128, 0.15)?, 0.98, 2)?;
    measure("lake4", FrozenLake::default().model()?, 0.95, 3)?;
    measure("lake8", FrozenLake::large().model()?, 0.95, 3)?;
    measure("mix8", mixing(32, 8)?, 0.65, 8)?;
    measure("mix32", mixing(32, 32)?, 0.65, 32)?;
    measure("islands", connected(256, false)?, 0.99, 1)?;
    measure("ring", connected(256, true)?, 0.99, 1)
}
