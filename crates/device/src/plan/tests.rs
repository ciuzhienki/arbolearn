//! Check the first round independently of the packed layout and the tree kernel.

use super::*;
use crate::{Edge, State, Table};

const WIDTH: usize = 64;

fn model() -> Table {
    let states = (0..4)
        .map(|s| State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: (0..WIDTH)
                .map(|a| {
                    (a != 5).then(|| Edge {
                        child: 0,
                        prior: ((a * 3 + s) % 7) as f64,
                        reward: vec![a as f64],
                        discount: 0.,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&states).unwrap()
}

fn roots(masked: bool) -> Vec<Root> {
    (0..97)
        .map(|i| {
            let mut r = Root::new(i % 4);
            if i % 3 == 0 {
                r.budget = Some((i % 8) as u32);
            }
            if i % 5 == 0 {
                r.seed = Some((i * 11) as u64);
            }
            if masked && i % 7 == 0 {
                r.exclude = vec![0, 3, 3, 5];
            }
            r
        })
        .collect()
}

#[test]
fn only_adaptive_shortlists_follow_the_clipped_row_budget() {
    let table = model();
    let roots = [None, Some(0), Some(4), Some(16), Some(256)].map(|budget| Root {
        budget,
        ..Root::new(0)
    });
    for (count, widths) in [
        (None, [5, 1, 2, 5, 5]),
        (Some(0), [0; 5]),
        (Some(3), [3; 5]),
    ] {
        let cfg = Config {
            budget: 16,
            root: count.map(RootPolicy::from_candidates),
            ..Config::default()
        };
        let batch = Batch::new(&table, &roots, cfg).unwrap();
        for (row, (limit, width)) in batch
            .starts
            .iter()
            .zip([16, 0, 4, 16, 16].into_iter().zip(widths))
        {
            assert_eq!((row.budget, row.candidates.len()), (limit, width));
            if count.is_none() {
                assert_eq!(
                    arbolearn::search::Spec::<()>::adaptive(limit).root,
                    RootPolicy::Halving {
                        candidates: width as u32
                    }
                );
            }
        }
    }
}

#[test]
fn a_small_shortlist_sends_only_ranks_and_the_required_optional_planes() {
    let table = model();
    let cfg = Config {
        budget: 4,
        root: Some(RootPolicy::Halving { candidates: 4 }),
        ..Config::default()
    };
    for (masked, noisy, planes) in [
        (false, false, 0),
        (true, false, 1),
        (false, true, 1),
        (true, true, 2),
    ] {
        let cfg = Config {
            gumbel_scale: f64::from(noisy),
            ..cfg
        };
        let roots = roots(masked);
        let batch = Batch::new(&table, &roots, cfg).unwrap();
        let plan = batch.pack(&batch.starts).unwrap();
        let levels = plan.params[8] as usize;
        assert_eq!(
            plan.params.len(),
            HEADER
                + roots.len()
                    * (3 + 2 * levels + 4 + usize::from(plan.nodes > plan.common() * roots.len()))
        );
        assert_eq!(plan.reals.len(), 3 + planes * roots.len() * WIDTH);
    }
}

#[test]
fn duplicate_states_preserve_seed_order_tie_order_masks_and_budgets() {
    let table = model();
    for masked in [true, false] {
        let roots = roots(masked);
        for gumbel_scale in [0., 0.875] {
            for budget in [1, 4, 7] {
                let cfg = Config {
                    budget,
                    gumbel_scale,
                    seed: 19,
                    max_depth: Some(1),
                    root: Some(RootPolicy::Halving { candidates: 7 }),
                    ..Config::default()
                };
                let mut shared = Rng::new(cfg.seed);
                let mut expected = vec![0; WIDTH * roots.len()];
                for (r, visits) in roots.iter().zip(expected.as_chunks_mut::<WIDTH>().0) {
                    let mut private = r.seed.map(Rng::new);
                    let rng = private.as_mut().unwrap_or(&mut shared);
                    // Even an excluded or illegal slot advances the row's generator.
                    let noise: [f64; WIDTH] = std::array::from_fn(|_| gumbel_scale * rng.gumbel());
                    let prior = |a| ((a * 3 + r.state) % 7) as f64;
                    let mut order = (0..WIDTH)
                        .filter(|&a| a != 5 && prior(a) > 0. && !r.exclude.contains(&a))
                        .collect::<Vec<_>>();
                    let score = |a| prior(a).ln() + noise[a];
                    order.sort_by(|&i, &j| {
                        score(j)
                            .total_cmp(&score(i))
                            .then_with(|| prior(j).total_cmp(&prior(i)))
                    });
                    let n = r.budget.unwrap_or(budget).min(budget);
                    for &i in order.iter().take(n as usize) {
                        visits[i] = 1;
                    }
                }
                let c = table.search_columns(&roots, cfg, 4).unwrap();
                assert_eq!(c.visits, expected);
                assert_eq!(table.search_columns(&roots, cfg, 1).unwrap(), c);
                #[cfg(feature = "cuda")]
                assert_eq!(
                    table.cuda(0).search_columns(&roots, cfg).unwrap().visits,
                    expected
                );
            }
        }
    }
}

// An exclusion on an already illegal move forces row-specific preparation without changing the model.
fn compare_prefix(table: &Table, n: u32) -> Vec<u32> {
    let cfg = Config {
        budget: n,
        root: Some(RootPolicy::Halving { candidates: n }),
        max_depth: Some(1),
        ..Config::default()
    };
    let mut roots = (0..4).map(Root::new).collect::<Vec<_>>();
    let indexed = Batch::new(table, &roots, cfg).unwrap();
    for r in &mut roots {
        r.exclude = vec![5];
    }
    let masked = Batch::new(table, &roots, cfg).unwrap();
    assert!(indexed.inputs.index);
    assert!(!masked.inputs.index);
    assert_eq!(indexed.inputs.candidates, masked.inputs.candidates);
    assert_eq!(indexed.inputs.cuts, masked.inputs.cuts);
    assert_eq!(indexed.starts.len(), roots.len());
    for (before, after) in indexed.starts.iter().zip(&masked.starts) {
        assert_eq!((before.slots, before.budget), (after.slots, after.budget));
    }
    indexed.inputs.candidates
}

#[test]
fn an_index_grows_on_demand_and_is_invalidated_by_new_priors() {
    let table = model();
    assert_eq!(compare_prefix(&table, 1)[0], 2);
    for n in [7, 3, 8, 16, 17, 1, 37, 64, 2, 80] {
        compare_prefix(&table, n);
    }
    let snapshot = table.with_values(&[1., 7., -8., 2.]).unwrap();
    assert_eq!(compare_prefix(&table, 57), compare_prefix(&snapshot, 57));
    let zero = vec![0.; 2 + 2 * (WIDTH + 1)];
    let net = table.with_mlp(&[[0.]; 4], &zero).unwrap();
    assert_eq!(compare_prefix(&net, 1)[0], 0);
    assert_eq!(compare_prefix(&net, WIDTH as u32).len(), 4 * (WIDTH - 1));
    let rule = crate::Boltzmann::new(0.25).unwrap();
    let guided = net.with_lookahead(rule).unwrap();
    assert_eq!(compare_prefix(&guided, 1)[0], WIDTH as u32 - 1);
    assert_eq!(compare_prefix(&snapshot, 1)[0], 2);
}

#[test]
fn simultaneous_shortlists_agree_with_their_own_masked_reference() {
    let table = model();
    std::thread::scope(|scope| {
        for n in [2, 27, 33, 11, 56, 64, 28, 1] {
            let snapshot = table.with_values(&[f64::from(n); 4]).unwrap();
            scope.spawn(move || compare_prefix(&snapshot, n));
        }
    });
}

#[test]
fn zero_mass_is_uniform_before_any_prefix_is_indexed() {
    let actions = (0..WIDTH)
        .map(|slot| {
            (slot != 5).then(|| Edge {
                prior: 0.,
                child: 0,
                discount: 0.,
                reward: vec![0.],
            })
        })
        .collect();
    let state = State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions,
    };
    let table = Table::new(&vec![state; 4]).unwrap();
    assert_eq!(compare_prefix(&table, 7), [0, 1, 2, 3, 4, 6, 7].repeat(4));
    assert_eq!(compare_prefix(&table, 1), [0; 4]);
}

#[test]
fn bounded_workspaces_share_the_batch_noise_and_pack_only_the_current_trees() {
    let table = model();
    let roots = roots(true);
    let config = Config {
        gumbel_scale: 0.7,
        seed: 83,
        ..Config::default()
    };
    let reference = Batch::new(&table, &roots, config).unwrap();
    let full = reference.pack(&reference.starts).unwrap();
    for limit in [1, 13, 97, usize::MAX] {
        let mut counts = Vec::new();
        let rows: Vec<i64> = bounded(&table, &roots, config, limit, |plan, offset, rows| {
            counts.push(rows);
            assert!(rows <= limit && plan.nodes <= rows * (1 + config.budget as usize));
            assert_eq!(plan.params[0] as usize, rows);
            for plane in 0..2 * WIDTH {
                let a = 3 + plane * rows;
                let b = 3 + plane * roots.len() + offset;
                assert_eq!(plan.reals[a..a + rows], full.reals[b..b + rows]);
            }
            Ok((offset..offset + rows).map(|i| i as i64).collect())
        })
        .unwrap();
        assert_eq!(counts.len(), roots.len().div_ceil(limit));
        assert_eq!(rows, (0..97).collect::<Vec<_>>());
    }
}

#[test]
fn bounded_errors_retain_global_rows_and_validate_before_solving() {
    let table = model();
    let config = Config::default();
    let mut rows = roots(false);
    let invalid = |rows: &[Root], limit| {
        bounded::<Vec<i64>>(&table, rows, config, limit, |_, _, _| {
            unreachable!("a malformed batch cannot start")
        })
    };
    assert_eq!(invalid(&rows, 0), Err(Error::Config));
    assert_eq!(invalid(&[], 1), Err(Error::Dimensions));
    let mut calls = 0;
    let result = bounded::<Vec<i64>>(&table, &rows, config, 19, |_, offset, n| {
        calls += 1;
        if offset >= 38 {
            Err(Error::Numerical { row: 4 })
        } else {
            Ok(vec![0; n])
        }
    });
    assert_eq!(result, Err(Error::Numerical { row: 42 }));
    assert_eq!(calls, 3);
    rows[96].state = 17;
    assert_eq!(invalid(&rows, 19), Err(Error::Root { row: 96 }));
}

#[test]
fn smaller_blocks_can_fit_even_when_the_full_plan_exceeds_the_index_limit() {
    let table = model();
    let mut roots = vec![Root::new(0); 32];
    let cfg = Config {
        budget: 2_000_000,
        ..Config::default()
    };
    let nodes = |p: &mut Plan, _: usize| Ok(p.nodes);
    assert_eq!(
        largest(&table, &roots, cfg, usize::MAX, nodes),
        Err(Error::Dimensions)
    );
    assert_eq!(largest(&table, &roots, cfg, 4, nodes), Ok(8_000_004));
    assert_eq!(largest(&table, &roots, cfg, 0, nodes), Err(Error::Config));
    // A short tail with the highest budget may also be the largest workspace.
    for root in roots.iter_mut().take(31) {
        root.budget = Some(1);
    }
    assert_eq!(largest(&table, &roots, cfg, 31, nodes), Ok(2_000_001));
    assert_eq!(
        largest(&table, &roots, cfg, usize::MAX, nodes),
        Ok(2_000_063)
    );
}

#[test]
fn one_expensive_root_reserves_its_own_tail_without_splitting_the_launch() {
    let table = model();
    let mut roots = vec![Root::new(0); 32];
    for r in &mut roots {
        r.budget = Some(2);
    }
    roots[16].budget = Some(4096);
    let cfg = Config {
        budget: 4096,
        gumbel_scale: 0.5,
        seed: 35,
        ..Config::default()
    };
    let unsplit = Plan::new(&table, &roots, cfg).unwrap();
    let parts = Plan::blocks(&table, &roots, cfg, roots.len()).unwrap();
    let used: usize = parts.iter().map(|p| p.nodes).sum();
    assert_eq!(unsplit.common(), 3);
    assert_eq!(unsplit.nodes, 4097 + 31 * 3);
    assert_eq!(
        largest(&table, &roots, cfg, usize::MAX, |p, _| Ok(p.nodes)),
        Ok(unsplit.nodes)
    );
    assert_eq!(used, 4097 + 31 * 3);
    assert_eq!(parts.len(), 1);
    assert!(parts.iter().all(|p| !p.root_only));
    let capped = Config {
        max_depth: Some(1),
        ..cfg
    };
    // At most one child per shortlisted action can appear at depth one.
    let bounded = Plan::blocks(&table, &roots, capped, roots.len()).unwrap();
    assert!(bounded.iter().map(|p| p.nodes).sum::<usize>() <= 17 + 31 * 3);
    for r in &mut roots {
        r.budget = Some(1);
    }
    assert_eq!(Plan::blocks(&table, &roots, cfg, 32).unwrap().len(), 1);
}

#[test]
fn a_short_row_does_not_reduce_its_neighbors_projection_limit() {
    let table = model();
    for budgets in [
        [0, 64, 64, 64, 64, 64, 64, 64],
        [3, 5, 20, 43, 4, 33, 6, 9],
        [0, 0, 0, 0, 0, 8, 0, 0],
    ] {
        let roots = budgets.map(|budget| {
            let mut root = Root::new(0);
            root.budget = Some(budget);
            root
        });
        let cfg = Config {
            budget: 64,
            ..Config::default()
        };
        for limit in [0, 1, 2, 4, 8, 16, 32, usize::MAX] {
            let mut plan = Plan::new(&table, &roots, cfg).unwrap();
            let cells = budgets.map(|x| x as usize + 1);
            let expected = cells.iter().map(|&n| n.min(limit)).sum::<usize>();
            assert_eq!(
                plan.reserve_projections(limit, 64, roots.len(), None),
                expected
            );
            assert_eq!(plan.nodes, cells.iter().sum::<usize>());
        }
    }
}
