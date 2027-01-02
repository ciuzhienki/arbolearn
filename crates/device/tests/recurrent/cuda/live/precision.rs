//! Multistep deterministic f32 backups. The two state fields stay in f64.

use super::*;
use arbolearn_device::Recurrent;

struct Sum;

#[cube]
impl Dynamics for Sum {
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        child[0] = parent[0] * 0.997;
        child[1] = parent[1] + request.action as f64;
        reward[0] = child[1] * 0.1 - child[0] * 0.2;
        value[0] = child[0] * 0.19;
        prior[0] = 0.5;
        prior[1] = 0.5;
        (0usize, parameters[0])
    }
}

#[cube(launch)]
fn initialize(state: &mut [f64], actor: &mut [u32], priors: &mut [f64]) {
    let i = ABSOLUTE_POS;
    if i < actor.len() {
        actor[i] = 0;
        state[2 * i] = (i as f64 + 1.) / 128.;
        state[2 * i + 1] = -1.;
        priors[2 * i] = 1.;
        priors[2 * i + 1] = 1.;
    }
}

fn root(x: &CudaLiveRoots<'_>) -> Result<(), ()> {
    // SAFETY: Two states and two priors per row. Only outputs are bound.
    unsafe {
        initialize::launch(
            x.client,
            CubeCount::Static(x.actor.shape().0.div_ceil(64) as u32, 1, 1),
            CubeDim::new(x.client, 64),
            x.state.arg(),
            x.actor.arg(),
            x.prior.arg(),
        );
    }
    Ok(())
}

#[test]
fn compensated_search_matches_uploaded_columns_and_checks_discount() {
    let n = 67;
    let inputs = (0..n)
        .map(|i| Prediction {
            state: vec![(i as f64 + 1.) / 128., -1.],
            player: 0,
            chance: false,
            value: vec![0.],
            priors: vec![Some(1.), Some(1.)],
        })
        .collect::<Vec<_>>();
    let roots = (0..n).map(Root::new).collect::<Vec<_>>();
    let cfg = Config {
        budget: 97,
        trace_decay: 0.95,
        ..Config::default()
    };
    let model = Recurrent::<Sum>::new(&inputs, vec![0.995])
        .unwrap()
        .into_f32()
        .unwrap();
    let regular = model.cuda(0).search_columns(&roots, cfg).unwrap();
    let compensated = model
        .with_compensated_backups()
        .cuda(0)
        .search_columns(&roots, cfg)
        .unwrap();
    assert_ne!(regular.qvalues, compensated.qvalues);
    let mut shape = CudaLiveShape::new(n, 2, 1, 2);
    shape.compensated = true;
    let create = |discount| {
        CudaLiveSearch::<f32>::new(0, shape, cfg)
            .unwrap()
            .with_dynamics::<Sum>(vec![discount])
            .unwrap()
    };
    let mut live = create(0.995);
    assert_eq!(live.run_columns(root).unwrap(), compensated);
    assert_eq!(
        create(-1.).run_columns(root),
        Err(CallbackError::Search(Error::Transition { row: 0 }))
    );
}
