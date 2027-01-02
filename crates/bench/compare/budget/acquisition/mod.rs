//! Allocate observation packets from two frozen MCTS policies.

use super::{Fit, Frozen, GAMMA, Mdp, Result, STEPS, TASKS, Task, moves, sample, tasks::SAMPLES};
use arbolearn::{alloc::Waterfill, rl::mdp::PolicyComparison};

#[derive(Clone, Copy)]
enum Signal {
    Exposure,
    Error,
}

fn allocation(weights: &[f64], prior: u32, batch: u32) -> Vec<u32> {
    let mut out = vec![0; weights.len()];
    let uniform = weights.iter().all(|&w| w == 0.);
    let score = |i: usize, added| {
        let w = if uniform { 1. } else { weights[i] };
        let n = f64::from(prior + added);
        w * w / (n * (n + 1.))
    };
    Waterfill::new().assign(&mut out, batch, score);
    assert_eq!(out.iter().sum::<u32>(), batch);
    out
}

// No oracle access here. The query space, policies and two fitted-model
// summaries determine the entire packet before the first new observation.
fn weights(
    keys: &[(usize, usize)],
    choices: &[Frozen; 2],
    changes: &[PolicyComparison; 2],
    signal: Signal,
) -> Vec<f64> {
    keys.iter()
        .map(|&(s, a)| {
            let old = choices[0].policy[s];
            let new = choices[1].policy[s];
            if old != Some(a) && new != Some(a) {
                return 0.;
            }
            let x = changes[0].states[s];
            let y = changes[1].states[s];
            let weight = match signal {
                Signal::Exposure => x.discounted_visits + y.discounted_visits,
                Signal::Error => (y.contribution - x.contribution).abs(),
            };
            if old == new { weight } else { weight * 0.5 }
        })
        .collect()
}

fn check_model(model: &Mdp, expected: &Mdp) {
    assert_eq!(model.start(), expected.start());
    assert_eq!(model.states(), expected.states());
    assert_eq!(model.actions(), expected.actions());
    for s in 0..model.states() {
        for a in 0..model.actions() {
            assert_eq!(model.outcomes(s, a), expected.outcomes(s, a));
        }
    }
}

fn costs(pair: &[Frozen; 2]) -> (usize, usize) {
    let [short, long] = pair;
    (
        short.work.initial_rows + long.work.initial_rows,
        short.work.recurrent_rows + long.work.recurrent_rows,
    )
}

fn run(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let (mut scenario, a, b) = sample(task, seed)?;
    let c = scenario.observe()?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let verify = scenario.model(&c)?;
    let pilot = a.pooled(&b).pooled(&c);
    let anchor = scenario.model(&pilot)?;
    let pair = fit.freeze(&fit.fitted)?;
    let compare = |policy: &Frozen| {
        fit.fitted
            .compare_dynamics(&verify, &policy.policy, GAMMA, STEPS)
    };
    let changes = [compare(&pair[0])?, compare(&pair[1])?];
    for report in &changes {
        assert!(report.residual().abs() < 1e-9);
    }
    let batch = u32::try_from(a.draws)?;
    let queries = scenario.queries()?;
    let keys = queries.keys();
    let uniform = vec![SAMPLES; keys.len()];
    let empty = vec![0; keys.len()];
    assert_eq!(uniform.iter().sum::<u32>(), batch);
    let assign = |signal| {
        let w = weights(keys, &pair, &changes, signal);
        let fallback = w.iter().all(|&x| x == 0.);
        (allocation(&w, pilot.per_row, batch), fallback)
    };
    let (exposure, e) = assign(Signal::Exposure);
    let (error, d) = assign(Signal::Error);
    let plans = [
        ("pilot", empty, false),
        ("equal", uniform, false),
        ("exposure", exposure, e),
        ("error", error, d),
    ];
    let mut policies = Vec::new();
    for (name, counts, _) in &plans {
        let new = queries.augment(&pilot, counts)?;
        if *name == "pilot" {
            check_model(&new, &anchor);
        }
        let frozen = fit.freeze(&new)?;
        if smoke {
            check_model(&queries.augment(&pilot, counts)?, &new);
            if *name == "pilot" {
                assert_eq!(frozen, fit.freeze(&anchor)?);
            }
        }
        policies.push(frozen);
    }
    // The two adaptive arms each pay for both pilot searches.
    let (pre_roots, pre_edges) = costs(&pair);
    for ((name, counts, fallback), [short, long]) in plans.iter().zip(&policies) {
        let extra = counts.iter().sum::<u32>();
        assert_eq!(extra, if *name == "pilot" { 0 } else { batch });
        let (roots, edges) = if matches!(*name, "error" | "exposure") {
            (pre_roots, pre_edges)
        } else {
            (0, 0)
        };
        let active = counts.iter().filter(|&&n| n > 0).count();
        let peak = counts.iter().max().ok_or("no queries")?;
        println!(
            "packet,{task:?},{seed},{name},{},{extra},{active},{peak},{},{roots},{edges},{},{},{},{},{},{},{},{}",
            pilot.draws,
            u8::from(*fallback),
            short.work.initial_rows,
            short.work.recurrent_rows,
            long.work.initial_rows,
            long.work.recurrent_rows,
            short.score(&scenario.task)?,
            long.score(&scenario.task)?,
            moves(&short.policy)?,
            moves(&long.policy)?,
        );
    }
    Ok(())
}

fn panel(first: u64) -> Result<()> {
    println!(
        "\npacket,task,seed,arm,pilot,extra,active,peak,fallback,initial,recurrent,roots8,edges8,roots128,edges128,j8,j128,pi8,pi128"
    );
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in first..first + 256 {
            run(task, seed, trust, false).map_err(|e| format!("{task:?} seed {seed}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn equal_and_concentrated_packets() {
    assert_eq!(allocation(&[0.; 5], 48, 80), [16; 5]);
    assert_eq!(allocation(&[0., 2., 2., 0.], 48, 13), [0, 7, 6, 0]);
    let original = allocation(&[1., 2., 3.], 48, 100);
    assert_eq!(original, allocation(&[8., 16., 24.], 48, 100));
    assert_eq!(original[0], 0);
    assert!(original[2] > original[1]);
}

#[test]
fn real_query_counts_and_frozen_replays() -> Result<()> {
    for task in TASKS {
        for seed in [18_014, 18_015] {
            run(task, seed, 1., true)?;
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn description() -> Result<()> {
    panel(31_841_000)
}

#[test]
#[ignore]
fn confirmation() -> Result<()> {
    panel(31_842_000)
}

#[test]
fn allocation_matches_every_small_three_way_split() {
    for batch in 1..=12 {
        let w = [1., 4., 3.];
        let loss = |draws: &[u32]| {
            w.iter()
                .zip(draws)
                .map(|(weight, &n)| weight * weight / f64::from(2 + n))
                .sum::<f64>()
        };
        let cost = loss(&allocation(&w, 2, batch));
        for i in 0..=batch {
            for j in 0..=batch - i {
                assert!(cost <= loss(&[i, j, batch - i - j]) + 1e-14);
            }
        }
    }
}

#[test]
fn increasing_one_query_leaves_later_samples_unchanged() -> Result<()> {
    for task in TASKS {
        let (mut scenario, a, _) = sample(task, 8871)?;
        let queries = scenario.queries()?;
        let mut draws = vec![8; queries.keys().len()];
        let initial = queries.augment(&a, &draws)?;
        for n in [0, 4, 16] {
            draws[0] = n;
            let other = queries.augment(&a, &draws)?;
            for &(s, action) in &queries.keys()[1..] {
                assert_eq!(initial.outcomes(s, action), other.outcomes(s, action));
            }
        }
        assert!(queries.augment(&a, &draws[1..]).is_err());
    }
    Ok(())
}
