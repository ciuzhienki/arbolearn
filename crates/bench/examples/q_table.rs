//! Compare greedy table backups across legal action sets. See `docs/performance/regression/roots.md`.

use arbolearn::{
    rl::{Discrete, End, Step, Transition, control::QTable},
    root::{BranchRule, PriorUpdate, PriorValue, Rule},
};
use std::{hint::black_box, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Read = std::result::Result<f64, arbolearn::rl::control::Error>;
type Table = QTable<u32, u32>;
type Row = Transition<Discrete<u32, u32>, u32>;

fn fixture(n: u32, sparse: bool) -> Result<(Table, Table, Row)> {
    let mut table = Table::new(-3.)?;
    let mut critic = Table::new(-8.)?;
    table.set(0, 0, 1.)?;
    table.set(1, n + 2, f64::MAX)?;
    critic.set(1, n + 2, f64::MAX)?;
    for a in 1..=n {
        if sparse && a != 1 && a != n && a % 11 != 0 {
            continue;
        }
        let q = if a == 1 {
            -0.
        } else if a == n {
            0.
        } else {
            -(a as f64)
        };
        table.set(1, a, q)?;
        critic.set(1, a, (a as f64) - 4.)?;
    }
    let row = Transition {
        observation: Discrete::new(0, [0]),
        action: 0,
        info: (),
        next: Step {
            observation: Discrete::new(1, (1..=n).collect::<Vec<_>>()),
            reward: 1.,
            discount: 0.5,
            end: End::Truncated,
        },
    };
    Ok((table, critic, row))
}

fn check() -> Result<()> {
    for n in [1, 2, 3, 7, 16, 17, 32, 63, 64, 65, 127, 257, 1021] {
        for sparse in [false, true] {
            let (mut table, critic, mut row) = fixture(n, sparse)?;
            for rev in [false, true] {
                if rev {
                    row.next.observation.actions.reverse();
                }
                let obs = &row.next.observation;
                let scores = table.values(obs);
                let payoffs = critic.values(obs);
                for rule in [
                    BranchRule::from(Rule::Argmax),
                    Rule::GREEDY.into(),
                    Rule::Elite(1).into(),
                    Rule::Visits.into(),
                    Rule::EpsilonGreedy(1.).into(),
                    Rule::EpsilonGreedy(0.3).into(),
                    Rule::Boltzmann(0.9).into(),
                    PriorUpdate::new(0.).into(),
                    PriorUpdate::new(0.5).with_value(PriorValue::Soft).into(),
                ] {
                    let value = table.expected_value(obs, rule)?;
                    let single = table.expected_sarsa(&row, 1., 0.5, rule)?.target;
                    let double = table
                        .learner(1., 0.5, rule)?
                        .with_critic(&critic)
                        .update_one(&row)?
                        .target;
                    assert_eq!(
                        single.to_bits(),
                        row.next.backup(0.5).apply(value).to_bits()
                    );
                    if let BranchRule::Weighted(r) = rule
                        && r.is_greedy()
                    {
                        assert_eq!(value.to_bits(), r.expected(&scores)?.to_bits());
                        assert_eq!(
                            double.to_bits(),
                            row.next
                                .backup(0.5)
                                .apply(r.expected_with(&scores, &payoffs)?)
                                .to_bits()
                        );
                    }
                    println!(
                        "{n} {sparse} {rev} {rule:?} {:016x} {:016x} {:016x}",
                        value.to_bits(),
                        single.to_bits(),
                        double.to_bits()
                    );
                }
            }
        }
    }
    Ok(())
}

fn bench() -> Result<()> {
    for (n, sparse) in [
        (3, false),
        (16, false),
        (17, false),
        (257, false),
        (257, true),
        (1021, false),
    ] {
        let (mut table, critic, row) = fixture(n, sparse)?;
        let measure = |name: &str, run: &mut dyn FnMut() -> Read| -> Result<()> {
            let reps = 8192 / (n + 4);
            const BLOCKS: usize = 31;
            let mut samples = [0.; BLOCKS];
            for _ in 0..2 * reps {
                black_box(run()?);
            }
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..reps {
                    black_box(run()?);
                }
                *sample = start.elapsed().as_nanos() as f64 / f64::from(reps);
            }
            samples.sort_unstable_by(f64::total_cmp);
            println!(
                "{n},{sparse},{name},{reps},{BLOCKS},{:.5},{:.5}",
                samples.get(BLOCKS / 2).ok_or("missing timing block")?,
                samples
                    .get((95 * BLOCKS).div_ceil(100) - 1)
                    .ok_or("missing timing block")?
            );
            Ok(())
        };
        measure("expected", &mut || {
            table.expected_value(black_box(&row.next.observation), black_box(Rule::GREEDY))
        })?;
        for (name, rule, other) in [
            ("single", Rule::GREEDY, false),
            ("double", Rule::Argmax, true),
            ("shared", Rule::GREEDY, true),
            ("fixed", Rule::Visits, true),
        ] {
            let mut learner = table.learner(1., 0.5, black_box(rule))?;
            if other {
                learner = learner.with_critic(&critic);
            }
            measure(name, &mut || {
                Ok(learner.update_one(black_box(&row))?.target)
            })?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        None => check()?,
        Some("--bench") => bench()?,
        _ => return Err("usage: q_table [--bench]".into()),
    }
    Ok(())
}
