//! Explain the same frozen policies without additional search.

use super::{Frozen, GAMMA, Mdp, Result, STEPS, Task, fields};

type Move = Option<usize>;

// The mask selects which decisions in the long baseline to replace.
fn class(short: Move, base: Move, other: Move) -> usize {
    if base == other {
        0
    } else if other == short {
        1
    } else if base == short {
        2
    } else {
        4
    }
}

fn scores(model: &Mdp, base: &[Move], other: &[Move], classes: &[usize]) -> Result<[f64; 8]> {
    let all = classes.iter().fold(0, |a, b| a | b);
    let mut hybrid = base.to_vec();
    let mut values = [0.; 8];
    for mask in 0..8 {
        if mask & all != mask {
            values[mask] = values[mask & all];
            continue;
        }
        for ((slot, &kind), (&a, &b)) in hybrid.iter_mut().zip(classes).zip(base.iter().zip(other))
        {
            *slot = if mask & kind != 0 { b } else { a };
        }
        values[mask] = model.evaluate_policy(&hybrid, GAMMA, STEPS)?[model.start()];
    }
    Ok(values)
}

pub(super) fn record(
    task: Task,
    seed: u64,
    models: [&Mdp; 3],
    arms: &[(&str, [Frozen; 2])],
) -> Result<()> {
    let policy = |name| {
        arms.iter()
            .find(|(id, _)| *id == name)
            .map(|(_, rows)| rows)
    };
    let [short, base] = policy("A").ok_or("missing regular budgets")?;
    let [_, other] = policy("MS").ok_or("missing mixture")?;
    let (short, base, other) = (&short.policy, &base.policy, &other.policy);
    assert_eq!(short.len(), base.len());
    assert_eq!(base.len(), other.len());
    let classes = short
        .iter()
        .zip(base)
        .zip(other)
        .map(|((&s, &a), &b)| class(s, a, b))
        .collect::<Vec<_>>();
    let mut all = Vec::with_capacity(24);
    for model in models {
        all.extend(scores(model, base, other, &classes)?);
    }
    let report = models[0].compare_policies(base, other, GAMMA, STEPS)?;
    assert!((report.baseline - all[0]).abs() < 1e-9);
    assert!((report.candidate - all[7]).abs() < 1e-9);
    assert!(report.residual().abs() < 1e-9);
    println!("switch,{task:?},{seed},{}", fields(all.into_iter()));
    for (state, (row, &kind)) in report.states.iter().zip(&classes).enumerate() {
        if kind == 0 {
            assert_eq!(row.contribution, 0.);
            continue;
        }
        println!(
            "effect,{task:?},{seed},{state},{kind},{},{}",
            row.discounted_visits, row.contribution
        );
    }
    Ok(())
}

#[test]
fn decisions_are_disjoint_including_shared_changes() {
    let prior = Some(1);
    assert_eq!(class(prior, Some(2), Some(2)), 0);
    assert_eq!(class(prior, Some(2), prior), 1);
    assert_eq!(class(prior, prior, Some(2)), 2);
    assert_eq!(class(prior, Some(2), Some(3)), 4);
    assert_eq!(class(None, None, None), 0);
}
