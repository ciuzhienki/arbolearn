//! Independent one-step reference and deeper CPU and CUDA checks for a recurrent state.

use arbolearn::rl::{
    Discrete, Policy,
    latent::{Shape, Weights},
    planning::{OneStep, Planner},
};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;
use arbolearn_device::{Config, Error, Recurrent, Root};
use std::num::NonZeroU32;

fn weights(gated: bool, width: usize) -> Weights {
    let shape = if gated {
        Shape::gated(3, width, 3)
    } else {
        Shape::new(3, width, 3)
    }
    .unwrap();
    let data = (0..shape.parameters())
        .map(|i| ((i * 53 % 89) as f32 - 44.) * 0.007)
        .collect();
    Weights::new(shape, data).unwrap()
}

#[test]
fn latent_batches_mask_the_root_and_match_the_host_return() {
    for (gated, width) in [
        (true, 163),
        (false, 5),
        (false, 32),
        (true, 160),
        (false, 31),
        (true, 129),
        (true, 255),
    ] {
        let network = weights(gated, width);
        let h = network.encode(&[1., 0., -0.5], None).unwrap();
        let next = network.encode(&[0., 0., 1.], Some((&h, 2, -0.5))).unwrap();
        let obs = [
            Discrete::new(h.clone(), [2, 0]),
            Discrete::new(next.clone(), [1, 0, 2]),
            Discrete::new(next.clone(), [2]),
            Discrete::new(next, []),
        ];
        for gamma in [0.0, 0.9] {
            let recurrent = Recurrent::from_latent(&network, &obs, gamma).unwrap();
            let mut host = network.model(gamma).unwrap();
            let expected = OneStep::new(&mut host).values(&[&obs[0], &obs[1]]).unwrap();
            let roots = (0..37).map(|i| Root::new(i % 4)).collect::<Vec<_>>();
            for (depth, trace_decay) in [
                (Some(1), 1.),
                (Some(3), 1.),
                (None, 1.),
                (Some(3), 0.),
                (None, 0.375),
            ] {
                let cfg = Config {
                    budget: 24,
                    max_depth: depth,
                    trace_decay,
                    ..Default::default()
                };
                let batch = recurrent.search_parallel(&roots, cfg, 2).unwrap();
                assert_eq!(batch[0].visits[1], 0);
                assert_eq!(batch[2].action, Some(2));
                assert_eq!(batch[3].action, None);
                assert_eq!(batch[3].value, vec![0.]);
                if depth == Some(1) {
                    let mut planner = Planner::new(network.model(gamma).unwrap(), cfg.budget);
                    planner.spec.noise = Noise::Zero;
                    let mut policy = planner.recurrent().with_horizon(NonZeroU32::MIN);
                    for ((row, reference), root) in batch.iter().zip(&expected).zip(&obs) {
                        for &(a, q) in &reference.values {
                            assert!((q - row.qvalues[a][0]).abs() < 1e-6);
                        }
                        let decision = policy.act(root, &mut Rng::new(411)).unwrap();
                        assert_eq!(Some(decision.action), row.action);
                        for (a, p) in decision.info.policy {
                            assert!(
                                (p - row.improved[a]).abs() < 2e-5,
                                "{p} vs {}",
                                row.improved[a]
                            );
                        }
                    }
                }
                #[cfg(feature = "cuda")]
                {
                    let gpu = recurrent.cuda(0);
                    let mut prepared = gpu.prepare(&roots, cfg).unwrap();
                    let got = prepared.run().unwrap();
                    assert_eq!(got, prepared.run().unwrap());
                    for (a, b) in got.iter().zip(batch) {
                        assert_eq!(a.action, b.action);
                        assert_eq!(a.visits, b.visits);
                        let floats = |row: &arbolearn_device::Outcome| {
                            row.value
                                .iter()
                                .chain(&row.policy_value)
                                .chain(&row.improved)
                                .chain(row.qvalues.iter().flatten())
                                .copied()
                                .collect::<Vec<_>>()
                        };
                        for (x, y) in floats(a).into_iter().zip(floats(&b)) {
                            assert!((x - y).abs() < 1e-8, "{x} vs {y}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn reject_incompatible_snapshots_and_unusable_roots() {
    let network = weights(false, 5);
    let h = network.encode(&[0.; 3], None).unwrap();
    let obs = [Discrete::new(h.clone(), [1, 2])];
    assert!(matches!(
        Recurrent::from_latent(&weights(false, 5), &obs, 0.9),
        Err(Error::Model { state: 0 })
    ));
    assert!(matches!(
        Recurrent::from_latent(&network, &obs, f64::NAN),
        Err(Error::Config)
    ));
    assert!(matches!(
        Recurrent::from_latent(&network, &[], 0.9),
        Err(Error::Dimensions)
    ));
    for actions in [[0, 0], [0, 3]] {
        let bad = [Discrete::new(h.clone(), actions)];
        assert!(matches!(
            Recurrent::from_latent(&network, &bad, 0.9),
            Err(Error::Model { state: 0 })
        ));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn a_small_tail_keeps_the_schedule_of_the_original_latent_batch() {
    use arbolearn_device::cuda::LatentSchedule;
    let network = weights(true, 32);
    let h = network.encode(&[1., 0., -0.5], None).unwrap();
    let observations = [Discrete::new(h, [0, 1, 2])];
    let model = Recurrent::from_latent(&network, &observations, 0.95).unwrap();
    let cfg = Config {
        budget: 7,
        gumbel_scale: 1.,
        ..Config::default()
    };
    // Auto assigns one thread above 256 roots at this width. A fresh lookup for the last row would choose a warp.
    let roots = vec![Root::new(0); 257];
    for schedule in [
        LatentSchedule::Auto,
        LatentSchedule::Thread,
        LatentSchedule::Warp,
    ] {
        let gpu = model.cuda(0).with_schedule(schedule).unwrap();
        let full = gpu.search_columns(&roots, cfg).unwrap();
        let split = gpu.search_columns_bounded(&roots, cfg, 128).unwrap();
        assert_eq!(full, split);
        assert!(
            gpu.workspace_bytes(&roots, cfg, 128).unwrap()
                < gpu.workspace_bytes(&roots, cfg, usize::MAX).unwrap()
        );
    }
}

#[path = "latent/live.rs"]
mod live;
#[path = "latent/turns.rs"]
mod turns;

#[test]
fn compact_latent_tree_preserves_hidden_coordinates_and_scheduling() {
    let network = weights(true, 33);
    let h = network.encode(&[1., 0., -0.5], None).unwrap();
    let observations = [Discrete::new(h, [0, 1, 2])];
    let model = Recurrent::from_latent(&network, &observations, 0.95)
        .unwrap()
        .into_f32()
        .unwrap();
    let roots = vec![Root::new(0); 43];
    for max_depth in [Some(1), Some(2), Some(3), None] {
        let cfg = Config {
            budget: 19,
            max_depth,
            gumbel_scale: 1.,
            ..Config::default()
        };
        let expected = model.search_columns(&roots, cfg, 1).unwrap();
        assert_eq!(model.search_columns(&roots, cfg, 4).unwrap(), expected);
        #[cfg(feature = "cuda")]
        {
            use arbolearn_device::cuda::LatentSchedule;
            for schedule in [LatentSchedule::Thread, LatentSchedule::Warp] {
                let gpu = model.cuda(0).with_schedule(schedule).unwrap();
                let result = gpu.search_columns_bounded(&roots, cfg, 11).unwrap();
                assert_eq!(result, gpu.search_columns(&roots, cfg).unwrap());
                assert_eq!(result.visits, expected.visits);
                assert_eq!(result.action, expected.action);
                for (&a, &b) in result.qvalues.iter().zip(&expected.qvalues) {
                    assert!((a - b).abs() < 2e-6);
                }
            }
        }
    }
}

#[test]
fn variable_latent_capacities_preserve_projection_ownership() {
    let network = weights(true, 33);
    let state = network.encode(&[1., 0., -0.5], None).unwrap();
    let observations = [Discrete::new(state, [0, 1, 2])];
    let cfg = Config {
        budget: 43,
        gumbel_scale: 0.25,
        ..Config::default()
    };
    let model = Recurrent::from_latent(&network, &observations, 0.95)
        .unwrap()
        .with_projection_limit(8)
        .unwrap()
        .with_grouped_projections(true);
    let roots = (0..39)
        .map(|row| {
            let mut root = Root::new(0);
            root.budget = Some([0, 2, 33, 3, 1, 5, 20][row % 7]);
            root.seed = Some(row as u64);
            root
        })
        .collect::<Vec<_>>();
    let expected = roots
        .iter()
        .map(|r| {
            model
                .search(std::slice::from_ref(r), cfg)
                .unwrap()
                .pop()
                .unwrap()
        })
        .collect::<Vec<_>>();
    for workers in [1, 4] {
        assert_eq!(
            model.search_parallel(&roots, cfg, workers).unwrap(),
            expected
        );
    }
    #[cfg(feature = "cuda")]
    for schedule in [
        arbolearn_device::cuda::LatentSchedule::Thread,
        arbolearn_device::cuda::LatentSchedule::Warp,
    ] {
        let gpu = model.cuda(0).with_schedule(schedule).unwrap();
        let whole = gpu.search_columns(&roots, cfg).unwrap();
        assert_eq!(whole, gpu.search_columns_bounded(&roots, cfg, 1).unwrap());
        assert_eq!(whole, gpu.search_columns_bounded(&roots, cfg, 11).unwrap());
        let dense = vec![Root::new(0); roots.len()];
        assert!(
            gpu.workspace_bytes(&roots, cfg, usize::MAX).unwrap() * 2
                < gpu.workspace_bytes(&dense, cfg, usize::MAX).unwrap()
        );
    }
}

#[test]
fn projections_cross_both_tail_boundaries_before_revaluing_a_forest() -> Result<(), Error> {
    use arbolearn::root::TreeRule;
    let network = weights(true, 33);
    let observations = (0..8)
        .map(|i| {
            let state = network.encode(&[1., i as f32 / 8., -0.5], None).unwrap();
            Discrete::new(state, [0, 1, 2])
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 43,
        gumbel_scale: 0.25,
        ..Config::default()
    };
    let roots = [3, 5, 20, 43, 4, 33, 6, 9]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let mut root = Root::new((5 * i + 1) % 8);
            root.budget = Some(n);
            root.seed = Some((i * 91) as u64);
            root
        })
        .collect::<Vec<_>>();
    let model = |limit| {
        Recurrent::from_latent(&network, &observations, 0.95)?
            .with_projection_limit(limit)?
            .into_f32()
    };
    // At common=4 the first four nodes are interleaved. The next four
    // can still reuse projections. The last parents must compute their own.
    let cached = model(8)?;
    let plain = model(0)?;
    let rule = TreeRule::default().with_trace_decay(0.7);
    let priors = [1.; 24];
    let mut oracle = plain.search_forest(&roots, cfg, 1)?;
    let expected = oracle.prior_targets(rule, &priors, 1., 1)?;
    for grouped in [false, true] {
        let mut forest = model(8)?
            .with_grouped_projections(grouped)
            .search_forest(&roots, cfg, 1)?;
        assert_eq!(oracle.columns(), forest.columns());
        assert_eq!(expected, forest.prior_targets(rule, &priors, 1., 1)?);
    }
    assert_eq!(oracle.columns(), &cached.search_columns(&roots, cfg, 3)?);
    #[cfg(feature = "cuda")]
    for schedule in [
        arbolearn_device::cuda::LatentSchedule::Thread,
        arbolearn_device::cuda::LatentSchedule::Warp,
    ] {
        let mut whole = cached
            .cuda(0)
            .with_schedule(schedule)?
            .search_forest(&roots, cfg)?;
        let mut uncached = plain
            .cuda(0)
            .with_schedule(schedule)?
            .search_forest(&roots, cfg)?;
        assert_eq!(whole.columns()?, uncached.columns()?);
        assert_eq!(
            whole.prior_targets(rule, &priors, 1.)?,
            uncached.prior_targets(rule, &priors, 1.)?
        );
    }
    Ok(())
}

#[test]
fn horizon_keeps_dense_value_targets_without_the_final_policy_head() -> Result<(), Error> {
    use arbolearn::root::TreeRule;
    use arbolearn_device::RootPolicy;
    let shape = Shape::gated(3, 128, 65).unwrap();
    let params = (0..shape.parameters())
        .map(|i| ((i * 53 % 89) as f32 - 44.) * 0.0007)
        .collect();
    let network = Weights::new(shape, params).unwrap();
    let observations = (0..4)
        .map(|i| {
            let state = network.encode(&[1., i as f32 / 4., -0.5], None).unwrap();
            Discrete::new(state, (0..65).collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    let model =
        |limit| Recurrent::from_latent(&network, &observations, 0.97)?.with_projection_limit(limit);
    let roots = (0..4).map(Root::new).collect::<Vec<_>>();
    let rule = TreeRule::default().with_trace_decay(0.625);
    for depth in [1, 2] {
        let cfg = Config {
            budget: 800,
            max_depth: Some(depth),
            root: Some(RootPolicy::Halving { candidates: 4 }),
            ..Config::default()
        };
        // Thread with zero projections always calls the full model.
        let full = model(0)?;
        let cached = model(5)?;
        let mut dense = full.search_forest(&roots, cfg, 1)?;
        let mut compact = cached.search_forest(&roots, cfg, 1)?;
        assert_eq!(dense.columns(), compact.columns());
        assert_eq!(dense.revalue(0, rule)?, compact.revalue(0, rule)?);
        #[cfg(feature = "cuda")]
        {
            use arbolearn_device::cuda::LatentSchedule;
            let reference = full.cuda(0).with_schedule(LatentSchedule::Thread)?;
            let expected = reference.search_columns(&roots, cfg)?;
            for schedule in [LatentSchedule::Thread, LatentSchedule::Warp] {
                let gpu = cached.cuda(0).with_schedule(schedule)?;
                assert_eq!(gpu.search_columns(&roots, cfg)?, expected);
                assert_eq!(gpu.search_columns_bounded(&roots, cfg, 3)?, expected);
            }
        }
    }
    Ok(())
}
