//! Feed decisions directly to the next search. The CPU calculations
//! here are independent checks, never inputs to the device trajectory.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]
use super::*;
use arbolearn_device::cuda::{
    CudaActions, CudaLiveRoots, CudaLiveSearch, CudaLiveShape, CudaMatrix, CudaRows,
};
use arbolearn_device::{Dynamics, Request};

#[path = "live/precision.rs"]
mod precision;
#[path = "live/sequence.rs"]
mod sequence;

#[cube(launch)]
fn update(
    words: &[u32],
    state: &mut [f64],
    actor: &mut [u32],
    value: &mut [f64],
    prior: &mut [f64],
    mask: &mut [u32],
    budget: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < words.len() {
        let word = words[i];
        if word <= 2 {
            let steps = (i as u32 + word) % 5;
            state[i] = steps as f64;
            actor[i] = if steps == 2 { 1u32 } else { 0u32 };
            value[i] = steps as f64;
            if steps != 0 {
                prior[2 * i] = 1.;
                prior[2 * i + 1] = 3.;
            }
            if word > 0 && i % 3 == 1 {
                mask[2 * i + (word - 1) as usize] = 1;
            }
            budget[i] = (3 * i as u32 + word) % 17;
        }
    }
}

enum Previous<'a> {
    Start(&'a CudaMatrix<u32>),
    Action(&'a CudaActions),
    Column(CudaRows<'a, u32>),
}

impl Previous<'_> {
    fn submit(&self, b: &CudaLiveRoots<'_>) -> Result<(), &'static str> {
        let (n, h) = b.state.shape();
        assert_eq!(h, 1);
        assert_eq!(b.prior.shape(), (n, 2));
        assert_eq!(b.value.shape(), (n, 1));
        assert_eq!(b.budget.shape(), (n, 1));
        // SAFETY: The input is an independent column of u32 on the
        // supplied client. Only the callback output planes are modified.
        unsafe {
            let previous = match self {
                Previous::Start(w) => {
                    assert_eq!(w.shape(), (n, 1));
                    assert_eq!(w.client().service_id(), b.client.service_id());
                    w.arg()
                }
                Previous::Column(words) => {
                    assert_eq!(words.shape(), (n, 1));
                    words.arg()
                }
                Previous::Action(a) => {
                    assert_eq!(a.words().shape(), (n, 1));
                    assert_eq!(a.client().service_id(), b.client.service_id());
                    a.words().arg()
                }
            };
            update::launch(
                b.client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new(b.client, 64),
                previous,
                b.state.arg(),
                b.actor.arg(),
                b.value.arg(),
                b.prior.arg(),
                b.exclude.arg(),
                b.budget.arg(),
            );
        }
        Ok(())
    }
}

fn reference(words: &[u32], config: Config) -> arbolearn_device::Columns {
    reference_at(words, config, None)
}

fn reference_at(words: &[u32], mut config: Config, turn: Option<u32>) -> arbolearn_device::Columns {
    config.rollout_seed = rollout::turn_seed(config.rollout_seed, turn.unwrap_or(0));
    let mut states = Vec::new();
    let mut roots = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        let steps = (i + word as usize) % 5;
        states.push(start(steps as f64));
        let mut root = Root::new(i);
        root.seed = turn.map(|t| rollout::root_seed(config.seed, t, i as u32));
        root.budget = Some((3 * i as u32 + word) % 17);
        if word > 0 && i % 3 == 1 {
            root.exclude.push(word as usize - 1);
        }
        roots.push(root);
    }
    let model = BatchedModel::new(states).unwrap().with_chance();
    let cpu = model.search_columns(&roots, config, cpu).unwrap();
    let uploaded = model
        .cuda(0)
        .unwrap()
        .search_columns(&roots, config, gpu)
        .unwrap();
    // Compare every column exactly within CUDA. Across CPU and CUDA
    // only the exponential in the policy and its expectation can round
    // differently on these small dyadic transitions.
    assert_eq!(cpu.action, uploaded.action);
    assert_eq!(cpu.visits, uploaded.visits);
    assert_eq!(cpu.qvalues, uploaded.qvalues);
    assert_eq!(cpu.value, uploaded.value);
    for (host, device) in [
        (&cpu.improved, &uploaded.improved),
        (&cpu.policy_value, &uploaded.policy_value),
    ] {
        assert_eq!(host.len(), device.len());
        for (i, (x, y)) in host.iter().zip(device).enumerate() {
            assert!((x - y).abs() <= 8. * f64::EPSILON, "slot {i}, {x} vs {y}");
        }
    }
    uploaded
}

#[test]
fn live_actions_feed_the_next_root_without_a_host_read() {
    let n = 139;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    for max_depth in [Some(1), None] {
        let cfg = Config {
            budget: 13,
            rollout_seed: 135,
            root: None,
            max_depth,
            ..Config::default()
        };
        let mut live = CudaLiveSearch::<f64>::new(0, shape, cfg).unwrap();
        let start = CudaMatrix::from_rows(1, vec![0u32; n], 0).unwrap();
        let first = live
            .submit_actions(|x| Previous::Start(&start).submit(x), gpu)
            .unwrap();
        let second = live
            .submit_actions(|x| Previous::Action(&first).submit(x), gpu)
            .unwrap();
        let third = live
            .into_forest(|x| Previous::Action(&second).submit(x), gpu)
            .unwrap();
        drop(start);
        let expected = reference(&vec![0; n], cfg);
        let encode = |a: &[i64]| a.iter().map(|v| (v + 1) as u32).collect::<Vec<_>>();
        let next = reference(&encode(&expected.action), cfg);
        let end = reference(&encode(&next.action), cfg);
        assert_eq!(third.columns().unwrap(), end);
        assert_eq!(second.read().unwrap(), next.action);
        assert_eq!(first.read().unwrap(), expected.action);
    }
}

#[test]
fn live_errors_propagate_by_lane_and_a_new_prediction_clears_the_row() {
    let n = 71;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    let cfg = Config {
        budget: 6,
        ..Config::default()
    };
    let mut live = CudaLiveSearch::<f32>::new(0, shape, cfg).unwrap();
    let mut words = vec![0u32; n];
    words[65] = CudaActions::NUMERICAL;
    let bad = CudaMatrix::from_rows(1, words, 0).unwrap();
    let start = Previous::Start(&bad);
    let first = live.submit_actions(|x| start.submit(x), gpu).unwrap();
    let second = live
        .submit_actions(|x| Previous::Action(&first).submit(x), gpu)
        .unwrap();
    let invalid = live.submit_actions(|_| Ok(()), gpu).unwrap();
    let clean = CudaMatrix::from_rows(1, vec![0u32; n], 0).unwrap();
    assert_eq!(
        live.run_columns(|_| Err("reset"), gpu),
        Err(CallbackError::Model("reset"))
    );
    let actual = live
        .run_columns(|x| Previous::Start(&clean).submit(x), gpu)
        .unwrap();
    let expected = reference(&vec![0; n], cfg);
    assert_eq!(actual.visits, expected.visits);
    assert_eq!(actual.action, expected.action);
    assert_eq!(invalid.read(), Err(Error::Transition { row: 0 }));
    assert_eq!(second.read(), Err(Error::Transition { row: 65 }));
    let codes = first.into_matrix().unwrap().read().unwrap();
    assert_eq!(codes[65], CudaActions::TRANSITION);
    for (i, &code) in codes.iter().enumerate() {
        if i != 65 {
            assert_eq!(i64::from(code) - 1, expected.action[i]);
        }
    }
}

#[cube(launch)]
fn wide(
    state: &mut [u64],
    actors: &mut [u32],
    priors: &mut [f64],
    exclude: &mut [u32],
    budgets: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < actors.len() {
        let a = priors.len() / actors.len();
        state[i] = 0xfedc_ba98_7654_3210u64 + i as u64;
        actors[i] = (i % 2) as u32;
        budgets[i] = (i % 64) as u32;
        for j in 0..a {
            if j < i % 43 {
                priors[i * a + j] = ((j + i) % 7) as f64;
            }
            if (j + 3 * i) % 8 == 1 {
                exclude[i * a + j] = 1;
            }
        }
    }
}

#[cube(launch)]
fn pay(state: &[u64], actions: &[u32], actors: &mut [u32], reward: &mut [f64]) {
    let row = ABSOLUTE_POS;
    if row < actors.len() {
        let expected = 0xfedc_ba98_7654_3210u64 + row as u64;
        if actions[row] < 43 && state[row] == expected {
            actors[row] = 1;
            let v = (actions[row] % 5) as f64;
            reward[row * 2] = v;
            reward[row * 2 + 1] = -v;
        }
    }
}

fn last(b: &CudaExpansion<'_, u64>) -> Result<(), ()> {
    let n = b.actor.shape().0;
    // SAFETY: This search has two players and one state word.
    // The kernel writes only to actor and reward on the supplied client.
    unsafe {
        pay::launch(
            b.client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new(b.client, 64),
            b.state.arg(),
            b.action.arg(),
            b.actor.arg(),
            b.reward.arg(),
        );
    }
    Ok(())
}

#[test]
fn wide_live_roots_match_uploaded_predictions_at_all_halving_boundaries() {
    let n = 133;
    let shape = CudaLiveShape::new(n, 1, 2, 43);
    let model = BatchedModel::new(
        (0..n)
            .map(|i| Prediction {
                state: vec![0xfedc_ba98_7654_3210u64 + i as u64],
                player: i % 2,
                chance: false,
                value: vec![0.; 2],
                priors: (0..43)
                    .map(|j| (j < i % 43).then_some(((j + i) % 7) as f64))
                    .collect(),
            })
            .collect(),
    )
    .unwrap()
    .into_f32()
    .unwrap()
    .with_compensated_backups();
    let uploaded = model.cuda_typed::<u64>(0).unwrap();
    let roots = (0..n)
        .map(|i| Root {
            budget: Some((i % 64) as u32),
            exclude: (0..43).filter(|j| (j + 3 * i) % 8 == 1).collect(),
            ..Root::new(i)
        })
        .collect::<Vec<_>>();
    for rule in [
        None,
        Some(arbolearn_device::RootPolicy::Halving { candidates: 13 }),
        Some(arbolearn_device::RootPolicy::Interior),
    ] {
        let cfg = Config {
            budget: 59,
            root: rule,
            search_single_action: true,
            max_depth: Some(1),
            gumbel_scale: if rule.is_none() { 0.8 } else { 0. },
            seed: 9024,
            ..Config::default()
        };
        let expected = uploaded.search_columns(&roots, cfg, last).unwrap();
        let mut shape = shape;
        shape.compensated = true;
        let mut live = CudaLiveSearch::<f32, u64>::new(0, shape, cfg).unwrap();
        let actual = live
            .run_columns(
                |x| {
                    // SAFETY: All bindings are the row-major output planes.
                    // Their types and sizes match the shape passed to new.
                    unsafe {
                        wide::launch(
                            x.client,
                            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                            CubeDim::new(x.client, 64),
                            x.state.arg(),
                            x.actor.arg(),
                            x.prior.arg(),
                            x.exclude.arg(),
                            x.budget.arg(),
                        );
                    }
                    Ok(())
                },
                last,
            )
            .unwrap();
        assert_eq!(actual.action, expected.action);
        assert_eq!(actual.visits, expected.visits);
        assert_eq!(actual.qvalues, expected.qvalues);
        assert_eq!(actual, expected);
    }
}

struct CountDown;

#[cube]
impl Dynamics for CountDown {
    fn step(
        req: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        let remaining = parent[0] - 1.;
        child[0] = remaining;
        reward[0] = score(req.rollout_seed, req.row, req.visit, req.action as u32);
        value[0] = remaining;
        if remaining > 0. {
            prior[0] = 1.;
            prior[1] = 3.;
        }
        let actor = if remaining == 2. { 1usize } else { 0usize };
        (actor, parameters[0])
    }
}

#[test]
fn compiled_live_dynamics_preserve_error_lanes_and_readouts() {
    let n = 149;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    let cfg = Config {
        budget: 39,
        rollout_seed: 1,
        search_single_action: true,
        ..Config::default()
    };
    let create = || CudaLiveSearch::<f64>::new(0, shape, cfg).unwrap();
    assert!(matches!(
        create().with_dynamics::<CountDown>(vec![f64::NAN]),
        Err(Error::Config)
    ));
    let mut live = create().with_dynamics::<CountDown>(vec![0.5]).unwrap();
    let mut words = vec![0u32; n];
    words[32] = CudaActions::TRANSITION;
    let bad = CudaMatrix::from_rows(1, words.clone(), 0).unwrap();
    let invalid = live
        .submit_actions(|x| Previous::Start(&bad).submit(x))
        .unwrap();
    words[32] = 0;
    let start = CudaMatrix::from_rows(1, words.clone(), 0).unwrap();
    let first = live
        .submit_actions(|x| Previous::Start(&start).submit(x))
        .unwrap();
    let second = live
        .run_columns(|x| Previous::Action(&first).submit(x))
        .unwrap();
    let forest = live
        .into_forest(|x| Previous::Start(&start).submit(x))
        .unwrap();
    let expected = reference(&words, cfg);
    let next = reference(
        &expected
            .action
            .iter()
            .map(|x| (x + 1) as u32)
            .collect::<Vec<_>>(),
        cfg,
    );
    assert_eq!(second, next);
    assert_eq!(forest.columns().unwrap(), expected);
    assert_eq!(first.read().unwrap(), expected.action);
    assert_eq!(invalid.read(), Err(Error::Transition { row: 32 }));
}

#[test]
fn empty_budget_reuses_the_same_reporting_kernel_without_expansion() {
    let n = 37;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    let words = vec![0u32; n];
    let matrix = CudaMatrix::from_rows(1, words.clone(), 0).unwrap();
    let start = Previous::Start(&matrix);
    for root in [None, Some(arbolearn_device::RootPolicy::Interior)] {
        let cfg = Config {
            budget: 0,
            root,
            ..Config::default()
        };
        let mut live = CudaLiveSearch::<f64>::new(0, shape, cfg).unwrap();
        let actual = live
            .run_columns(|b| start.submit(b), |_| Err("unexpected expansion"))
            .unwrap();
        let expected = reference(&words, cfg);
        assert_eq!(actual, expected);
        // The transition parameter would be invalid if the model ran.
        let mut compiled = live.with_dynamics::<CountDown>(vec![-1.]).unwrap();
        let actions = compiled.submit_actions(|b| start.submit(b)).unwrap();
        let tree = compiled.into_forest(|b| start.submit(b)).unwrap();
        assert_eq!(actions.read().unwrap(), expected.action);
        assert_eq!(tree.columns().unwrap(), expected);
    }
}
