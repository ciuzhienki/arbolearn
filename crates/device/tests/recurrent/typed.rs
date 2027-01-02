//! The state and parameter representation must survive every schedule.
use super::*;
use arbolearn_device::TypedDynamics;

struct Counter;

impl arbolearn_device::HostDynamics<u64> for Counter {
    fn predict_batch(weights: &[u64], mut batch: arbolearn_device::HostBatch<'_, u64>) {
        for i in 0..batch.rows() {
            batch.predict_row::<Self>(weights, i);
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
impl TypedDynamics<u64> for Counter {
    #[allow(clippy::indexing_slicing)]
    fn predict(
        request: Request,
        parameters: &[u64],
        parent: &[u64],
        child: &mut [u64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        let x = parent[0];
        if x > parameters[0] {
            child[0] = x - 1u64;
            prior[0] = 1.;
            value[0] = 3.;
            reward[0] = if request.action == 0 { 1. } else { -1. };
        } else if x == parameters[0] {
            reward[0] = 3.;
        } else {
            reward[0] = if request.action == 1 { 2. } else { 0. };
        }
        (0usize, 1.)
    }
}

#[cfg(feature = "cuda")]
#[cube]
impl arbolearn_device::cuda::WarpDynamics<u64> for Counter {
    fn predict_warp(
        request: Request,
        parameters: &[u64],
        parent: &[u64],
        child: &mut [u64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        // One lane writes all replies, another supplies the tuple. The
        // other lanes deliberately return a different actor and discount.
        if UNIT_POS_PLANE == 31 {
            let (_actor, _discount) =
                Counter::predict(request, parameters, parent, child, reward, value, prior);
        }
        if UNIT_POS_PLANE == 0 {
            (0usize, 1.)
        } else {
            (1usize, 0.)
        }
    }
}

#[test]
fn adjacent_high_words_survive_rebind_search_and_batching() {
    // All three adjacent words round to the same f64. The first row
    // needs a second prediction from a freshly expanded state.
    let inputs = [u64::MAX - 1, u64::MAX - 3].map(|x| input(0).map_state(|_| vec![x]));
    let params = vec![u64::MAX - 2];
    let model = Recurrent::<Counter, f64, u64>::typed(&inputs, params).unwrap();
    let cfg = Config {
        budget: 19,
        max_depth: Some(2),
        search_single_action: true,
        gumbel_scale: 0.,
        ..Config::default()
    };
    let roots = [Root::new(0), Root::new(1)];
    let rows = model.search(&roots, cfg).unwrap();
    assert_eq!(rows[0].qvalues, [vec![4.], vec![2.]]);
    assert_eq!(rows[1].qvalues, [vec![0.], vec![2.]]);
    let reversed = [inputs[1].clone(), inputs[0].clone()];
    let rebound = model.rebind(&reversed).unwrap();
    assert_eq!(rebound.search_actions(&roots, cfg, 2).unwrap(), [1, 0]);
    let many: Vec<_> = (0..257).map(|i| Root::new(i % 2)).collect();
    let expected = model.search_parallel(&many, cfg, 3).unwrap();
    let batched = model.rebind(&inputs).unwrap().with_host_batch(true);
    assert_eq!(batched.search_parallel(&many, cfg, 3).unwrap(), expected);
    for (actual, row) in expected.iter().zip(rows.iter().cycle()) {
        assert_eq!(actual, row);
    }

    #[cfg(feature = "cuda")]
    {
        let gpu = model.cuda(0);
        assert_eq!(
            gpu.search_actions_bounded(&many, cfg, 13).unwrap(),
            model.search_actions(&many, cfg, 2).unwrap()
        );
        assert_eq!(gpu.search(&roots, cfg).unwrap(), rows);
        assert_eq!(
            gpu.batched()
                .search(&roots, cfg, |b| gpu.predict_batch(b))
                .unwrap(),
            rows
        );
        let gpu = gpu.with_warp_dynamics();
        assert_eq!(gpu.search_bounded(&many, cfg, 13).unwrap(), expected);
        let other = gpu.rebind(&reversed).unwrap();
        assert_eq!(other.search_actions(&roots, cfg).unwrap(), [1, 0]);
        assert_eq!(
            gpu.to_f32().unwrap().search_actions(&roots, cfg).unwrap(),
            [0, 1]
        );
    }
    let single = model.into_f32().unwrap().with_compensated_backups();
    let columns = single.search_columns(&roots, cfg, 2).unwrap();
    assert_eq!(columns.action, [0, 1]);
    assert_eq!(
        single.search_forest(&roots, cfg, 1).unwrap().columns(),
        &columns
    );
    #[cfg(feature = "cuda")]
    {
        let gpu = single.into_cuda(0).with_warp_dynamics();
        assert_eq!(gpu.search_columns_bounded(&roots, cfg, 1).unwrap(), columns);
        assert_eq!(
            gpu.batched()
                .search_columns(&roots, cfg, |b| gpu.predict_batch(b))
                .unwrap(),
            columns
        );
    }
}

struct Divide;

#[cfg_attr(feature = "cuda", cube)]
impl TypedDynamics<f32> for Divide {
    #[allow(clippy::indexing_slicing)]
    fn predict(
        _request: Request,
        parameters: &[f32],
        parent: &[f32],
        child: &mut [f32],
        reward: &mut [f64],
        _value: &mut [f64],
        _prior: &mut [f64],
    ) -> (usize, f64) {
        child[0] = parent[0] / parameters[0];
        reward[0] = child[0] as f64;
        (0usize, 0.)
    }
}

#[cfg(feature = "cuda")]
#[cube]
impl arbolearn_device::cuda::WarpDynamics<f32> for Divide {
    #[allow(clippy::indexing_slicing)]
    fn predict_warp(
        _request: Request,
        parameters: &[f32],
        parent: &[f32],
        child: &mut [f32],
        reward: &mut [f64],
        _value: &mut [f64],
        _prior: &mut [f64],
    ) -> (usize, f64) {
        if UNIT_POS_PLANE == 17 {
            child[0] = parent[0] / parameters[0];
        }
        sync_plane();
        if UNIT_POS_PLANE == 0 {
            reward[0] = child[0] as f64;
        }
        (0usize, 0.)
    }
}

#[test]
fn state_arithmetic_is_independent_of_search_precision() {
    type Net = Recurrent<Divide, f64, f32>;
    let states = |x| [input(0).map_state(|_| vec![x])];
    let inputs = states(1.);
    assert!(matches!(
        Net::typed(&inputs, vec![f32::NAN]),
        Err(Error::Config)
    ));
    assert!(matches!(
        Net::typed(&states(f32::INFINITY), vec![1.]),
        Err(Error::Model { state: 0 })
    ));
    let model = Net::typed(&inputs, vec![3.]).unwrap();
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 4,
        max_depth: Some(1),
        ..Config::default()
    };
    let rows = model.search(&roots, cfg).unwrap();
    let expected = f64::from(1f32 / 3.);
    assert_ne!(expected, 1f64 / 3.);
    assert_eq!(rows[0].qvalues, [vec![expected], vec![expected]]);
    let invalid = Net::typed(&inputs, vec![0.]).unwrap();
    assert_eq!(
        invalid.search(&roots, cfg),
        Err(Error::Transition { row: 0 })
    );
    #[cfg(feature = "cuda")]
    {
        let gpu = model.cuda(0);
        assert_eq!(gpu.search(&roots, cfg).unwrap(), rows);
        assert_eq!(
            invalid.cuda(0).search(&roots, cfg),
            Err(Error::Transition { row: 0 })
        );
        assert_eq!(gpu.with_warp_dynamics().search(&roots, cfg).unwrap(), rows);
        assert_eq!(
            invalid.cuda(0).with_warp_dynamics().search(&roots, cfg),
            Err(Error::Transition { row: 0 })
        );
    }
}

#[cfg(feature = "cuda")]
mod live {
    use super::*;
    use arbolearn_device::cuda::{CudaLiveRoots, CudaLiveSearch, CudaLiveShape};

    #[cube(launch)]
    #[allow(clippy::indexing_slicing)]
    fn initialize(state: &mut [u64], actor: &mut [u32], prior: &mut [f64]) {
        let i = ABSOLUTE_POS;
        if i < actor.len() {
            state[i] = if i & 1usize == 0 {
                u64::MAX - 1u64
            } else {
                u64::MAX - 3u64
            };
            actor[i] = 0;
            prior[2 * i] = 1.;
            prior[2 * i + 1] = 1.;
        }
    }

    fn roots(b: &CudaLiveRoots<'_, u64>) -> Result<(), Error> {
        // SAFETY: The live shape has one u64 state, one actor and two
        // priors per row. These three disjoint outputs use b.client.
        unsafe {
            initialize::launch(
                b.client,
                CubeCount::Static(b.actor.shape().0.div_ceil(64) as u32, 1, 1),
                CubeDim::new(b.client, 64),
                b.state.arg(),
                b.actor.arg(),
                b.prior.arg(),
            );
        }
        Ok(())
    }

    #[test]
    fn compiled_sequences_preserve_word_states_across_device_roots() {
        let n = 67;
        let shape = CudaLiveShape::new(n, 1, 1, 2);
        let cfg = Config {
            budget: 19,
            max_depth: Some(2),
            search_single_action: true,
            ..Config::default()
        };
        let mut live = CudaLiveSearch::<f32, u64>::new(0, shape, cfg)
            .unwrap()
            .with_dynamics::<Counter>(vec![u64::MAX - 2])
            .unwrap();
        let expected = (0..n).map(|i| (i % 2) as i64).collect::<Vec<_>>();
        assert_eq!(live.run_columns(roots).unwrap().action, expected);
        let actions = live
            .submit_sequence(3, |_, _, x| roots(x))
            .unwrap()
            .read()
            .unwrap();
        assert_eq!(actions, expected.repeat(3));
        assert_eq!(
            live.submit_actions(roots).unwrap().read().unwrap(),
            expected
        );
    }
}
