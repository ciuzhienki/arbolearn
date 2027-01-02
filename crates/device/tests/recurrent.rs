//! Deterministic and stochastic rules compiled from the same Rust code.
use arbolearn_device::{Config, Dynamics, Error, Prediction, Recurrent, Request, Root, rollout};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

struct Model;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Model {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let phase = parent[0];
        child[0] = phase + 1.0;
        child[1] = parent[1] + 1.0;
        let mut actor = 0usize;
        let mut discount = 1.0_f64;
        if phase == 0.0 {
            if request.action == 1 {
                reward[0] = parameters[0];
            } else {
                actor = 1;
                priors[0] = 1.0;
                priors[1] = 3.0;
                reward[0] = 1.0;
                discount = 0.5;
                value[0] = 2.0;
            }
        } else if phase == 1.0 {
            reward[0] = if request.action == 1 { 3.0 } else { -1.0 };
        } else if phase == 2.0 {
            discount = -0.5;
        } else if phase == 3.0 {
            actor = 2;
        } else if phase == 4.0 {
            priors[0] = -2.0;
        } else if phase == 5.0 {
            actor = 1;
            priors[1] = 0.0;
        } else if phase == 6.0 {
            child[1] = parent[1] * 2.0;
        } else if phase == 7.0 {
            reward[0] = parent[1] * 2.0;
        } else if phase == 8.0 {
            value[0] = parent[1] * 2.0;
        } else if phase == 9.0 {
            reward[0] = request.row as f64 + request.action as f64;
        }
        (actor, discount)
    }
}

fn input(i: usize) -> Prediction {
    Prediction {
        state: vec![i as f64, if i >= 6 { f64::MAX } else { 0.0 }],
        value: vec![0.0],
        player: 0,
        chance: false,
        priors: vec![Some(1.0); 2],
    }
}

#[test]
fn prediction_shape_and_parameter_validation() {
    let test =
        |inputs: &[Prediction], params| Recurrent::<Model>::new(inputs, params).err().unwrap();
    assert_eq!(test(&[], vec![0.0]), Error::Dimensions);
    let mut bad = input(1);
    bad.state.clear();
    assert_eq!(test(&[bad.clone()], vec![]), Error::Dimensions);
    assert_eq!(test(&[input(0), bad], vec![]), Error::Model { state: 1 });
    assert_eq!(test(&[input(0)], vec![f64::NAN]), Error::Config);
    let mut bad = input(0);
    bad.state[0] = f64::INFINITY;
    assert_eq!(test(&[bad], vec![]), Error::Model { state: 0 });
    let mut bad = input(0);
    bad.priors[0] = Some(f64::NAN);
    assert_eq!(test(&[bad], vec![]), Error::Model { state: 0 });
}

#[test]
fn afterstate_backup_and_invalid_outputs() {
    let inputs = (0..9).map(input).collect::<Vec<_>>();
    let model = Recurrent::<Model>::new(&inputs, vec![0.25]).unwrap();
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 64,
        ..Default::default()
    };
    assert_eq!(model.search(&roots, cfg), Err(Error::Transition { row: 0 }));
    let model = model.with_chance();
    let cpu = model.search(&roots, cfg).unwrap();
    assert_eq!(cpu[0].action, Some(0));
    assert_eq!(model.search_actions(&roots, cfg, 1).unwrap(), [0]);
    assert_eq!(cpu[0].qvalues, [vec![2.0], vec![0.25]]);
    #[cfg(feature = "cuda")]
    let gpu = model.cuda(0);
    #[cfg(feature = "cuda")]
    {
        let result = gpu.search(&roots, cfg).unwrap();
        assert_eq!(gpu.search_actions(&roots, cfg).unwrap(), [0]);
        let policy = gpu.prepare(&roots, cfg).unwrap().run_decisions().unwrap();
        assert_eq!(policy.shape(), (1, 2, 1));
        let snapshot = policy.read().unwrap();
        assert_eq!(snapshot.policy.as_slice(), result[0].improved);
        assert_eq!(snapshot.value.as_slice(), result[0].policy_value);
        assert_eq!(result[0].visits, cpu[0].visits);
        assert_eq!(result[0].qvalues, cpu[0].qvalues);
        let rule = arbolearn::root::Rule::Visits;
        let expected = gpu
            .search_columns(&roots, cfg)
            .unwrap()
            .targets_with(0, rule)
            .unwrap();
        let mut snapshot = gpu.prepare(&roots, cfg).unwrap().run_roots(0).unwrap();
        let actual = snapshot.run(rule).unwrap();
        for (x, y) in actual.value.iter().zip(expected.value) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    let mut rows = vec![Root::new(0); 43];
    for index in [15, 21, 34] {
        rows[index] = Root::new(2);
    }
    for workers in [1, 2, 7] {
        assert_eq!(
            model.search_parallel(&rows, cfg, workers),
            Err(Error::Transition { row: 15 })
        );
    }
    for bad in 2..9 {
        let mixed = [Root::new(0), Root::new(bad), Root::new(1)];
        let error = Err(Error::Transition { row: 1 });
        assert_eq!(model.search(&mixed, cfg), error);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(gpu.search(&mixed, cfg), error);
            assert_eq!(
                gpu.search_actions(&mixed, cfg),
                Err(Error::Transition { row: 1 })
            );
            assert!(matches!(
                gpu.prepare(&mixed, cfg).unwrap().run_decisions(),
                Err(Error::Transition { row: 1 })
            ));
            assert!(matches!(
                gpu.prepare(&mixed, cfg).unwrap().run_roots(0),
                Err(Error::Transition { row: 1 })
            ));
        }
    }
}

struct ParameterCount;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for ParameterCount {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        parameters: &[f64],
        _parent: &[f64],
        _child: &mut [f64],
        reward: &mut [f64],
        _value: &mut [f64],
        _priors: &mut [f64],
    ) -> (usize, f64) {
        reward[0] = parameters.len() as f64 + request.row as f64;
        (0usize, 0.0_f64)
    }
}

#[test]
fn kernel_observes_exact_logical_parameter_count_including_zero() {
    for count in [0, 1, 3, 129] {
        let model = Recurrent::<ParameterCount>::new(&[input(0)], vec![1.0; count]).unwrap();
        let roots = vec![Root::new(0); 29];
        let config = Config {
            budget: 4,
            ..Default::default()
        };
        let result = model.search(&roots, config).unwrap();
        for (i, row) in result.iter().enumerate() {
            assert_eq!(row.qvalues[0][0], (count + i) as f64);
        }
        assert_eq!(model.search_parallel(&roots, config, 5).unwrap(), result);
        #[cfg(feature = "cuda")]
        assert_eq!(model.cuda(0).search(&roots, config).unwrap(), result);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn bounded_recurrent_keeps_the_input_index_and_translates_failures() {
    // Row eight enters the chance state from phase zero. Other live rows pay out their original batch index.
    let model = Recurrent::<Model>::new(&[input(0), input(9), input(2)], vec![1.0])
        .unwrap()
        .with_chance();
    let gpu = model.cuda(0);
    let mut roots = vec![Root::new(1); 19];
    roots[8].state = 0;
    let cfg = Config {
        budget: 7,
        gumbel_scale: 0.75,
        seed: 71,
        ..Config::default()
    };
    let cpu = model.search(&roots, cfg).unwrap();
    let rows = gpu.search(&roots, cfg).unwrap();
    assert_eq!(rows.len(), cpu.len());
    for (host, device) in cpu.iter().zip(&rows) {
        assert_eq!(host.action, device.action);
        assert_eq!(host.visits, device.visits);
        assert_eq!(host.qvalues, device.qvalues);
        assert_eq!(host.improved, device.improved);
        assert_eq!(host.policy_value, device.policy_value);
        // Updating a running mean can round differently across devices. Block sizes on one device must still agree exactly.
        assert_eq!(device.value.len(), 1);
        assert!((host.value[0] - device.value[0]).abs() <= f64::EPSILON * device.value[0].abs());
    }
    assert_eq!(rows[18].qvalues, vec![vec![18.], vec![19.]]);
    let reference = gpu.search_columns(&roots, cfg).unwrap();
    for n in [1, 6, 19, 21] {
        assert_eq!(gpu.search_bounded(&roots, cfg, n).unwrap(), rows);
        assert_eq!(
            gpu.search_columns_bounded(&roots, cfg, n).unwrap(),
            reference
        );
        assert_eq!(
            gpu.search_actions_bounded(&roots, cfg, n).unwrap(),
            reference.action
        );
    }
    roots[13].state = 2;
    roots[15].state = 2;
    let error = Error::Transition { row: 13 };
    assert_eq!(model.search(&roots, cfg).unwrap_err(), error);
    assert_eq!(gpu.search_bounded(&roots, cfg, 6).unwrap_err(), error);
    assert_eq!(
        gpu.search_columns_bounded(&roots, cfg, 6).unwrap_err(),
        error
    );
    assert_eq!(
        gpu.search_actions_bounded(&roots, cfg, 6).unwrap_err(),
        error
    );
    roots[18].state = 9;
    assert_eq!(
        gpu.search_bounded(&roots, cfg, 6),
        Err(Error::Root { row: 18 })
    );
}

struct Simulation;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Simulation {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        _parameters: &[f64],
        _parent: &[f64],
        _child: &mut [f64],
        reward: &mut [f64],
        _value: &mut [f64],
        _priors: &mut [f64],
    ) -> (usize, f64) {
        let seed = rollout::stream(request.rollout_seed, request.row, request.visit);
        // Force frequent rejection so the next unit draw checks stream alignment.
        let (rank, state) = rollout::index(seed, 2147483649u32);
        let (u, _) = rollout::unit(state);
        reward[0] = (rank & 255u32) as f64 + u;
        (0usize, 0.0_f64)
    }
}

#[test]
fn simulated_leaf_values_keep_global_rows_under_parallel_and_bounded_execution() {
    let start = Prediction {
        state: vec![0.],
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(1.), Some(1.)],
    };
    let model = Recurrent::<Simulation>::new(std::slice::from_ref(&start), vec![]).unwrap();
    let cfg = Config {
        budget: 2,
        rollout_seed: 17,
        ..Config::default()
    };
    let roots = vec![Root::new(0); 137];
    let expected = model.search(&roots, cfg).unwrap();
    for (row, result) in expected.iter().enumerate() {
        assert_eq!(result.visits, [1, 1]);
        for visit in 0..2 {
            let (rank, state) = rollout::index(rollout::stream(17, row, visit), 2147483649);
            let q = f64::from(rank & 255) + rollout::unit(state).0;
            assert!(result.qvalues.contains(&vec![q]));
        }
    }
    assert_eq!(model.search_parallel(&roots, cfg, 4).unwrap(), expected);
    let other = Config {
        rollout_seed: u32::MAX,
        ..cfg
    };
    let changed = model.search(&roots, other).unwrap();
    assert_ne!(expected, changed);
    assert_eq!(
        expected,
        model
            .search(
                &roots,
                Config {
                    seed: u64::MAX,
                    ..cfg
                }
            )
            .unwrap()
    );
    let batched = arbolearn_device::BatchedModel::new(vec![start]).unwrap();
    for (config, reference) in [(cfg, &expected), (other, &changed)] {
        let batch = batched
            .search(&roots, config, |requests, replies| {
                for r in requests {
                    let (rank, state) = rollout::index(r.stream(), 2147483649);
                    let reward = f64::from(rank & 255) + rollout::unit(state).0;
                    replies.push(arbolearn_device::Transition {
                        child: Prediction {
                            state: vec![0.],
                            value: vec![0.],
                            priors: vec![None; 2],
                            chance: false,
                            player: 0,
                        },
                        discount: 0.,
                        reward: vec![reward],
                    });
                }
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(&batch, reference);
    }
    #[cfg(feature = "cuda")]
    {
        let gpu = model.cuda(0);
        for (host, device) in changed
            .iter()
            .zip(gpu.search_bounded(&roots, other, 17).unwrap())
        {
            assert_eq!(host.qvalues, device.qvalues);
        }
        let actual = gpu.search(&roots, cfg).unwrap();
        assert_eq!(gpu.search_bounded(&roots, cfg, 21).unwrap(), actual);
        for (host, device) in expected.iter().zip(actual) {
            assert_eq!(host.visits, device.visits);
            assert_eq!(host.action, device.action);
            assert_eq!(host.qvalues, device.qvalues);
        }
    }
}

#[test]
fn rebound_predictions_keep_parameters_chance_and_precision_while_old_roots_remain_live() {
    let original = Recurrent::<Model>::new(&[input(1)], vec![0.25])
        .unwrap()
        .with_chance();
    let inputs = [input(0), input(1)];
    let fresh = Recurrent::<Model>::new(&inputs, vec![0.25])
        .unwrap()
        .with_chance();
    let roots = [Root::new(0), Root::new(1), Root::new(0)];
    let cfg = Config::default();
    let previous = original.search(&roots[..1], cfg).unwrap();
    let rebound = original.rebind(&inputs).unwrap();
    let expected = fresh.search(&roots, cfg).unwrap();
    assert_eq!(rebound.search(&roots, cfg).unwrap(), expected);
    assert_ne!(expected[0].qvalues, previous[0].qvalues);
    assert_eq!(original.search(&roots[..1], cfg).unwrap(), previous);
    #[cfg(feature = "cuda")]
    {
        let gpu = original.cuda(0);
        let mut old = gpu.prepare(&roots[..1], cfg).unwrap();
        let next = gpu.rebind(&inputs).unwrap();
        assert_eq!(
            next.search(&roots, cfg).unwrap(),
            fresh.cuda(0).search(&roots, cfg).unwrap()
        );
        assert_eq!(old.run().unwrap(), gpu.search(&roots[..1], cfg).unwrap());
        drop(old);
        drop(gpu);
        assert_eq!(
            next.search(&roots, cfg).unwrap()[0].qvalues,
            expected[0].qvalues
        );
    }
    let original = original.into_f32().unwrap().with_compensated_backups();
    let fresh = fresh.into_f32().unwrap().with_compensated_backups();
    let rebound = original.rebind(&inputs).unwrap();
    assert_eq!(
        rebound.search(&roots, cfg).unwrap(),
        fresh.search(&roots, cfg).unwrap()
    );
    #[cfg(feature = "cuda")]
    {
        let next = original.into_cuda(0).rebind(&inputs).unwrap();
        assert_eq!(
            next.search(&roots, cfg).unwrap(),
            fresh.into_cuda(0).search(&roots, cfg).unwrap()
        );
    }
}

#[test]
fn rebinding_validates_the_existing_layout_before_publishing_the_model() {
    let original = Recurrent::<Model>::new(&[input(1)], vec![0.25]).unwrap();
    let check = |rows: &[Prediction]| original.rebind(rows).err().unwrap();
    assert_eq!(check(&[]), Error::Dimensions);
    assert_eq!(
        check(&[Prediction {
            state: vec![1.],
            ..input(0)
        }]),
        Error::Dimensions
    );
    assert_eq!(
        check(&[Prediction {
            value: vec![1.; 2],
            ..input(0)
        }]),
        Error::Dimensions
    );
    assert_eq!(
        check(&[Prediction {
            priors: vec![None],
            ..input(0)
        }]),
        Error::Dimensions
    );
    let mut bad = input(0);
    bad.state[1] = f64::INFINITY;
    assert_eq!(check(&[input(1), bad]), Error::Model { state: 1 });
    let mut wide = input(0);
    wide.value[0] = f64::MAX;
    assert!(original.rebind(&[wide.clone()]).is_ok());
    let compact = original.into_f32().unwrap();
    assert!(matches!(
        compact.rebind(&[wide]),
        Err(Error::Model { state: 0 })
    ));
}

#[cfg(feature = "cuda")]
#[path = "recurrent/cuda.rs"]
mod cuda;

#[path = "recurrent/weights.rs"]
mod weights;

#[path = "recurrent/typed.rs"]
mod typed;

#[path = "recurrent/host.rs"]
mod host;
