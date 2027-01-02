//! Separate the host and device stages of the mixed-actor comparison.

use super::*;
use crate::{Edge, RootPolicy, State, Table};
use arbolearn::root::Rule;
use std::time::Instant;

fn problem(states: usize, actions: usize) -> Table {
    let rows = (0..states)
        .map(|i| State {
            player: i % 2,
            chance: false,
            value: vec![((i % 11) as f64 - 5.) / 16., ((i % 9) as f64 - 4.) / 8.],
            actions: (0..actions)
                .map(|a| {
                    if (i + a).is_multiple_of(7) {
                        return None;
                    }
                    let z = (i as i64 - 3 * a as i64).rem_euclid(17) as f64;
                    Some(Edge {
                        child: (i + 5 * a + 1) % states,
                        prior: ((a + 3 * i) % actions + 1) as f64,
                        reward: vec![(((a + 2 * i) % 13) as f64 - 6.) / 4., (z - 8.) / 4.],
                        discount: 0.5,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&rows).unwrap()
}

#[test]
#[ignore = "per-stage timings on an otherwise idle accelerator"]
fn compare_joint_phases() {
    for (rows, states, actions, budget) in [
        (256, 64, 16, 8),
        (4096, 64, 16, 8),
        (4096, 64, 64, 16),
        (4096, 4096, 64, 16),
    ] {
        let table = problem(states, actions);
        let roots = (0..rows).map(|r| Root::new(r % states)).collect::<Vec<_>>();
        let cfg = Config {
            budget,
            max_depth: Some(1),
            root: Some(RootPolicy::Halving { candidates: budget }),
            ..Config::default()
        };
        let rules = (Rule::GREEDY, Rule::Boltzmann(0.75));
        let start = Instant::now();
        let plan = Plan::new(&table, &roots, cfg).unwrap();
        let first_ms = start.elapsed().as_secs_f64() * 1000.;
        let bytes = plan.reals.len() * size_of::<f64>() + plan.params.len() * size_of::<u32>();
        drop(plan);
        let expected = table
            .search_forest(&roots, cfg, 4)
            .unwrap()
            .targets_parallel(rules.0, rules.1, 4)
            .unwrap();
        let device = table.cuda(0);
        let sync = || cubecl::future::block_on(device.client.sync()).unwrap();
        sync();
        let mut times: [Vec<f64>; 4] = Default::default();
        for round in 0..24 {
            let start = Instant::now();
            let plan = Plan::new(&table, &roots, cfg).unwrap();
            let packed = Instant::now();
            let mut search = device.allocate(plan, rows);
            sync();
            let uploaded = Instant::now();
            search.launch();
            sync();
            let done = Instant::now();
            let actual = CudaForest::freeze(search)
                .read_targets(rules.0, rules.1)
                .unwrap();
            let end = Instant::now();
            if round >= 3 {
                for (dst, step) in times.iter_mut().zip([
                    packed - start,
                    uploaded - packed,
                    done - uploaded,
                    end - done,
                ]) {
                    dst.push(step.as_secs_f64() * 1000.);
                }
            }
            for (reference, result) in [
                (&expected.policy, actual.policy),
                (&expected.value, actual.value),
            ] {
                assert_eq!(reference.len(), result.as_slice().len());
                for (&x, &y) in reference.iter().zip(result.as_slice()) {
                    assert!((x - y).abs() < 1e-12, "{x} {y}");
                }
            }
        }
        let medians = times.map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            samples[samples.len() / 2]
        });
        println!(
            "Joint rows={rows} states={states} actions={actions} visits={budget} bytes={bytes} first_plan={first_ms:.4} plan/upload/search/labels {medians:.4?}"
        );
    }
}

#[test]
#[ignore = "compare transfer and decoding times on an otherwise idle GPU"]
fn compare_report_phases() {
    for (rows, actions) in [(256, 16), (4096, 16), (4096, 64), (4093, 67), (1024, 512)] {
        let table = problem(64, actions);
        let roots = (0..rows).map(|r| Root::new(r % 64)).collect::<Vec<_>>();
        let cfg = Config {
            budget: 8,
            max_depth: Some(1),
            root: Some(RootPolicy::Halving { candidates: 8 }),
            ..Default::default()
        };
        let device = table.cuda(0);
        let mut batch = device.prepare(&roots, cfg).unwrap();
        batch.launch();
        let reference: Columns = batch.read().unwrap();
        let mut times: [Vec<f64>; 3] = Default::default();
        for turn in 0..24 {
            let start = Instant::now();
            let output = device
                .client
                .read(vec![
                    batch.result.handle.clone(),
                    batch.scores.handle.clone(),
                ])
                .unwrap();
            let transfer = start.elapsed();
            let ints = u32::from_bytes(&output[0]);
            let floats = f64::from_bytes(&output[1]);
            if turn >= 3 {
                times[0].push(transfer.as_secs_f64() * 1000.);
            }
            for pass in 0..2 {
                let option = (turn + pass) % 2;
                let t = Instant::now();
                let cols: Columns = if option == 0 {
                    batch.plan.decode(ints, floats).unwrap()
                } else {
                    batch.plan.read_columns(ints, floats).unwrap()
                };
                let elapsed = t.elapsed();
                if turn >= 3 {
                    times[option + 1].push(elapsed.as_secs_f64() * 1000.);
                }
                assert_eq!(cols, reference);
            }
        }
        let medians = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        println!("Report {rows}x{actions} transfer/rows/columns {medians:.4?}");
    }
}

#[test]
fn bounded_tables_replay_the_full_mixed_schedule() {
    let table = problem(17, 13);
    let device = table.cuda(0);
    let roots = (0..69)
        .map(|r| {
            let mut root = Root::new(r % 17);
            if r % 5 == 0 {
                root.seed = Some((r * 13) as u64);
            }
            if r % 7 == 0 {
                root.exclude = vec![1, 3, 1];
            }
            if r % 3 == 0 {
                root.budget = Some((r % 8) as u32);
            }
            root
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 19,
        gumbel_scale: 0.5,
        seed: 101,
        ..Config::default()
    };
    let reference = device.search_columns(&roots, cfg).unwrap();
    let rows = device.search(&roots, cfg).unwrap();
    assert_eq!(device.search_bounded(&roots, cfg, 0), Err(Error::Config));
    for limit in [7, 34, 69, usize::MAX] {
        assert_eq!(
            device.search_columns_bounded(&roots, cfg, limit).unwrap(),
            reference
        );
        assert_eq!(device.search_bounded(&roots, cfg, limit).unwrap(), rows);
        assert_eq!(
            device.search_actions_bounded(&roots, cfg, limit).unwrap(),
            reference.action
        );
    }
}

#[test]
fn bounded_root_snapshots_match_all_at_once_and_keep_global_rows() {
    let table = problem(17, 13);
    let device = table.cuda(0);
    let mut roots = (0..37)
        .map(|i| {
            let mut root = Root::new(i % 17);
            if i % 3 == 0 {
                root.exclude = vec![1, 4, 11];
                root.seed = Some(i as u64);
            }
            root.budget = Some((i % 11 + 1) as u32);
            root
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 11,
        seed: 95,
        gumbel_scale: 0.75,
        ..Config::default()
    };
    let mut full = device.prepare(&roots, cfg).unwrap().run_roots(1).unwrap();
    for limit in [1, 7, 32, 37, usize::MAX] {
        let mut snapshot = device.search_roots_bounded(&roots, cfg, limit, 1).unwrap();
        for rule in [Rule::Visits, Rule::Boltzmann(0.3)] {
            assert_eq!(snapshot.run(rule).unwrap(), full.run(rule).unwrap());
        }
    }
    assert_eq!(
        device.search_roots_bounded(&roots, cfg, 0, 1).err(),
        Some(Error::Config)
    );
    assert_eq!(
        device.search_roots_bounded(&roots, cfg, 8, 2).err(),
        Some(Error::Dimensions)
    );
    roots[28].budget = Some(0);
    for limit in [7, 32, 37] {
        assert_eq!(
            device.search_roots_bounded(&roots, cfg, limit, 1).err(),
            Some(Error::Root { row: 28 })
        );
    }
}

pub(super) fn table_bytes<F: Clone>(b: &CudaSearch<'_, F>) -> usize {
    4 * (b.params.len + b.tree.len + b.result.len)
        + size_of::<F>() * (b.reals.len + b.data.len + b.scores.len)
}

#[test]
fn preflight_matches_the_reserved_buffers_and_checks_the_short_last_block() {
    let table = problem(3, 9);
    let gpu = table.cuda(0);
    let mut roots = vec![Root::new(0); 13];
    for root in roots.iter_mut().take(12) {
        root.budget = Some(1);
    }
    roots[12].exclude = vec![4, 6];
    let cfg = Config {
        budget: 90,
        gumbel_scale: 0.75,
        ..Config::default()
    };
    let whole = table_bytes(&gpu.prepare(&roots, cfg).unwrap());
    let last = table_bytes(&gpu.prepare(&roots[12..], cfg).unwrap());
    assert!(last > table_bytes(&gpu.prepare(&roots[..6], cfg).unwrap()));
    assert_eq!(gpu.workspace_bytes(&roots, cfg, 0), Err(Error::Config));
    assert_eq!(gpu.workspace_bytes(&roots, cfg, usize::MAX), Ok(whole));
    assert_eq!(gpu.workspace_bytes(&roots, cfg, 6), Ok(last));
    for single in [
        gpu.to_f32().unwrap(),
        gpu.to_f32().unwrap().with_compensated_backups(),
    ] {
        let need = table_bytes(&single.prepare(&roots, cfg).unwrap());
        assert!(need < whole);
        assert_eq!(single.workspace_bytes(&roots, cfg, usize::MAX), Ok(need));
        let block = roots
            .chunks(6)
            .map(|rs| table_bytes(&single.prepare(rs, cfg).unwrap()))
            .max()
            .unwrap();
        assert_eq!(single.workspace_bytes(&roots, cfg, 6), Ok(block));
    }
    let model = Recurrent::from_affine(
        &[[1.0]],
        &[1., 1., 0., 0., 0., 0., 1., 0.],
        &[0.75, 0.],
        &[0.; 6],
    )
    .unwrap();
    let gpu = model.cuda(0);
    roots[12].exclude.clear();
    let actual = |b: &CudaRollout<'_, crate::nn::Affine>| {
        table_bytes(&b.batch)
            + 8 * (b.latent.len + b.scratch.len + b.reward.len + b.value.len + b.prior.len)
    };
    assert_eq!(
        gpu.workspace_bytes(&roots, cfg, usize::MAX),
        Ok(actual(&gpu.prepare(&roots, cfg).unwrap()))
    );
    assert_eq!(
        gpu.workspace_bytes(&roots, cfg, 6),
        Ok(actual(&gpu.prepare(&roots[12..], cfg).unwrap()))
    );
}

#[test]
#[ignore = "time and size of bounded CUDA search on an otherwise idle accelerator"]
fn compare_bounded_workspaces() {
    let table = problem(101, 32);
    let gpu = table.cuda(0);
    let config = Config {
        budget: 64,
        ..Config::default()
    };
    for skew in [false, true] {
        let roots = (0..2048)
            .map(|i| {
                let mut r = Root::new(i % 101);
                if skew && i >= 256 {
                    r.budget = Some(4);
                }
                r
            })
            .collect::<Vec<_>>();
        let expected = gpu.search_actions(&roots, config).unwrap();
        let limits = [2048, 512, 256];
        let mut times = [vec![], vec![], vec![]];
        for k in 0..=12 {
            for j in 0..limits.len() {
                let index = (k + j) % limits.len();
                let start = Instant::now();
                let actions = gpu
                    .search_actions_bounded(&roots, config, limits[index])
                    .unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(actions, expected);
                if k > 0 {
                    times[index].push(ms);
                }
            }
        }
        for (limit, mut samples) in limits.into_iter().zip(times) {
            samples.sort_unstable_by(f64::total_cmp);
            let peak = gpu.workspace_bytes(&roots, config, limit).unwrap();
            let median = 0.5 * (samples[5] + samples[6]);
            println!("skew={skew} limit={limit} prepared_bytes={peak} actions_ms={median:.3}");
        }
    }
}

#[path = "tests/wide.rs"]
mod wide;

#[path = "tests/cooperative.rs"]
mod cooperative;
