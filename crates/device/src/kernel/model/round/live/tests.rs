//! Differential checks against the fixed-root planner. Compile these for
//! both search precisions even on a host without a CUDA runtime.

use super::*;
use crate::{
    Config, Error, Prediction, Root, RootPolicy, Table,
    plan::{self, Plan, Precision},
    table::Draft,
};

#[test]
fn device_shortlist_and_final_incomplete_round_match_every_phase() -> Result<(), Error> {
    let shape = plan::Shape {
        actions: 97,
        players: 2,
        stochastic: false,
        compensated: false,
        state_bytes: 0,
    };
    let cfg = Config {
        budget: 997,
        root: Some(RootPolicy::Halving { candidates: 97 }),
        ..Config::default()
    };
    let mut p = Plan::live::<Real>(shape, 1, cfg)?.params;
    let d = dims(&p);
    for budget in (0..165).chain([213, 511, 997, 1 << 28, i32::MAX as u32 - 1]) {
        assert_eq!(
            candidates(true, 0, budget),
            arbolearn::alloc::candidate_limit(budget)
        );
        for width in 1..=97u32 {
            schedule(d, 0, width, budget, &mut p);
            let expected = plan::phases(width as usize, budget);
            assert!(expected.len() <= d.levels);
            for i in 0..d.levels {
                let offset = HEADER + 3 + 2 * i;
                assert_eq!(
                    (p[offset], p[offset + 1]),
                    expected.get(i).copied().unwrap_or((u32::MAX, 0)),
                    "budget={budget} width={width} cut={i}"
                );
            }
        }
    }
    Ok(())
}

fn cases(actions: usize) -> Vec<Prediction<f64>> {
    (0..97)
        .map(|row| {
            let chance = row % 7 == 0;
            Prediction {
                state: row as f64,
                player: if chance { 0 } else { row % 2 },
                chance,
                value: vec![0.25, -0.75],
                priors: (0..actions)
                    .map(|a| {
                        if row % 13 == 0 || (a + row) % 6 == 0 {
                            return None;
                        }
                        Some(match row % 11 {
                            0 if !chance => 0.,
                            1 => f64::MAX,
                            2 => f64::from_bits(1 + a as u64),
                            _ if !chance => ((3 * row + a) % 5) as f64,
                            _ => 1. + (a % 3) as f64,
                        })
                    })
                    .collect(),
            }
        })
        .collect()
}

#[test]
fn live_roots_match_the_fixed_plan_after_device_normalization_and_exclusion() -> Result<(), Error> {
    for a in [1, 2, 3, 7, 16, 43, 65] {
        let rows = cases(a);
        let n = rows.len();
        let roots = rows
            .iter()
            .enumerate()
            .map(|(i, _)| Root {
                state: i,
                budget: Some((i % 59) as u32),
                seed: None,
                exclude: (0..a)
                    .filter(|&k| i % 17 == 0 || (k + i) % 10 == 2)
                    .collect(),
            })
            .collect::<Vec<_>>();
        let table = Draft::<Real>::new(Table::predictions(&rows)?)?.finish()?;
        let states = rows.iter().map(|r| r.state).collect::<Vec<_>>();
        let actors = rows
            .iter()
            .map(|r| if r.chance { 2 } else { r.player as u32 })
            .collect::<Vec<_>>();
        let values = rows
            .iter()
            .flat_map(|r| r.value.iter().copied())
            .collect::<Vec<_>>();
        let priors = rows
            .iter()
            .flat_map(|r| r.priors.iter().map(|p| p.unwrap_or(-1.)))
            .collect::<Vec<_>>();
        let masks = roots
            .iter()
            .flat_map(|r| (0..a).map(|k| u32::from(r.exclude.contains(&k))))
            .collect::<Vec<_>>();
        let budgets = roots
            .iter()
            .map(|r| r.budget.unwrap_or_default())
            .collect::<Vec<_>>();
        let shape = plan::Shape {
            actions: a,
            players: 2,
            stochastic: true,
            compensated: false,
            state_bytes: 0,
        };
        for root in [
            None,
            Some(RootPolicy::Halving { candidates: 11 }),
            Some(RootPolicy::Interior),
        ] {
            for search_single_action in [true, false] {
                let cfg = Config {
                    budget: 47,
                    search_single_action,
                    gumbel_scale: if search_single_action && root != Some(RootPolicy::Interior) {
                        0.6
                    } else {
                        0.
                    },
                    seed: 871,
                    root,
                    ..Config::default()
                };
                let reference = Plan::new(&table, &roots, cfg)?;
                let expected = dims(&reference.params);
                let plan = Plan::live::<Real>(shape, n, cfg)?;
                let d = dims(&plan.params);
                assert!(plan.rounds >= reference.rounds);
                let mut params = plan.params;
                let reals = Real::parameters(plan.reals);
                let mut index = vec![u32::MAX; (a + 2) * n];
                let mut weights = vec![Real::NAN; n * a];
                let mut estimates = vec![Real::NAN; 2 * n];
                let mut scores = vec![Real::NAN; plan.scores];
                let cap = match root {
                    Some(RootPolicy::Halving { candidates }) => candidates,
                    _ => 0,
                };
                let flags = u32::from(search_single_action) | (u32::from(root.is_none()) << 1);
                let mut wanted = Vec::new();
                for row in 0..n {
                    prepare(
                        row,
                        cfg.budget,
                        cap,
                        flags,
                        &states,
                        &actors,
                        &values,
                        &priors,
                        &masks,
                        &budgets,
                        &mut params,
                        &reals,
                        &mut index,
                        &mut weights,
                        &mut estimates,
                        &mut scores,
                    );
                    let i = row * (a + 2);
                    assert_eq!(&index[i..i + 2], &table.index[i..i + 2]);
                    plan::append_prior(&table, &roots[row], rows[row].chance, &mut wanted);
                    let at = HEADER + row;
                    for field in 0..3 + 2 * expected.levels {
                        assert_eq!(
                            params[at + field * n],
                            reference.params[at + field * n],
                            "root={root:?} width={a} row={row} field={field}"
                        );
                    }
                    for rank in 0..params[at + 2 * n] as usize {
                        assert_eq!(
                            params[at + (3 + 2 * d.levels + rank) * n],
                            reference.params[at + (3 + 2 * expected.levels + rank) * n]
                        );
                    }
                }
                assert_eq!(estimates, *table.values);
                assert_eq!(weights, Real::parameters(wanted));
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_root_is_cleared_even_when_masked_or_out_of_budget() -> Result<(), Error> {
    let shape = plan::Shape {
        actions: 3,
        players: 1,
        stochastic: true,
        compensated: false,
        state_bytes: 0,
    };
    let mut plan = Plan::live::<Real>(shape, 1, Config::default())?;
    for (actor, s, y, bad) in [
        (0, 1., 0., f64::NAN),
        (0, 1., 1., -2.),
        (0, 1., f64::NEG_INFINITY, 1.),
        (0, f64::NAN, 1., 1.),
        (1, 1., 1., 0.),
        (2, 1., 1., 1.),
        (u32::MAX, 1., 1., 1.),
    ] {
        let mut index = [0; 5];
        let mut weights = [1.; 3];
        let mut estimates = [1.];
        prepare(
            0,
            5,
            3,
            0,
            &[s],
            &[actor],
            &[y],
            &[-1., 0., bad],
            &[1; 3],
            &[0],
            &mut plan.params,
            &[],
            &mut index,
            &mut weights,
            &mut estimates,
            &mut [0.; 32],
        );
        assert_eq!(index[0], u32::MAX);
        assert_eq!(weights, [-1.; 3]);
        assert_eq!(estimates, [0.]);
        assert_eq!(plan.params[HEADER + 1], 0);
        assert_eq!(plan.params[HEADER + 2], 0);
    }
    Ok(())
}
