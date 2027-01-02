//! A frozen ReLU head inside the same recurrent search as user dynamics.
use super::*;
use crate::nn;

struct ReLU;

#[cube]
fn advance(start: usize, step: usize, parent: &[f64], action: usize, child: &mut [f64]) {
    let mut j = start;
    while j < parent.len() {
        child[j] = parent[j] * 0.5 + (action as f64) / 128.;
        j += step;
    }
}

#[cube]
impl Dynamics for ReLU {
    fn step(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        advance(0usize, 1usize, parent, request.action, child);
        reward[0] = child[0];
        let good = nn::mlp(weights, &*child, priors, value);
        let valid = nn::logit_weights(priors);
        let discount = if good && valid { 0.875 } else { -1. };
        (0usize, discount)
    }
}

#[cube]
impl WarpDynamics<f64> for ReLU {
    fn predict_warp(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        advance(
            UNIT_POS_PLANE as usize,
            32usize,
            parent,
            request.action,
            child,
        );
        sync_plane();
        let good = nn::warp_mlp(weights, &*child, priors, value);
        let mut discount = 0.875_f64;
        if UNIT_POS_PLANE == 0 {
            reward[0] = child[0];
            let valid = nn::logit_weights(priors);
            if !good || !valid {
                discount = -1.;
            }
        }
        (0usize, discount)
    }
}

fn root(inputs: usize, actions: usize) -> Prediction {
    Prediction {
        state: vec![0.5; inputs],
        player: 0,
        chance: false,
        value: vec![0., 0.],
        priors: vec![Some(1.); actions],
    }
}

fn head(inputs: usize, hidden: usize, actions: usize) -> Result<Recurrent<ReLU>, Error> {
    let n = actions + 2;
    let size = (inputs + 1 + n) * hidden + n;
    let w = (0..size)
        .map(|k| (((k * 73 + 37) % 101) as f64 - 50.) / 512.)
        .collect();
    Recurrent::new(&[root(inputs, actions)], w)
}

#[test]
fn warp_mlp_matches_scalar_for_partial_and_multiple_tiles() -> Result<(), Error> {
    let cfg = Config {
        budget: 41,
        max_depth: Some(3),
        ..Config::default()
    };
    let roots = vec![Root::new(0); 17];
    for (i, h, a) in [
        (1, 1, 3),
        (7, 31, 30),
        (31, 32, 31),
        (33, 33, 32),
        (65, 129, 65),
        (9, 3, 129),
    ] {
        let model = head(i, h, a)?;
        let thread = model.cuda(0);
        let warp = model.cuda(0).with_warp_dynamics();
        let expected = thread.search(&roots, cfg)?;
        for (row, (actual, target)) in warp.search(&roots, cfg)?.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual, target,
                "inputs={i}, hidden={h}, actions={a}, row={row}"
            );
        }
        assert_eq!(
            warp.to_f32()?.search(&roots, cfg)?,
            thread.to_f32()?.search(&roots, cfg)?
        );
    }
    Ok(())
}

#[test]
fn a_nonfinite_hidden_unit_invalidates_the_entire_warp() -> Result<(), Error> {
    let cfg = Config {
        budget: 1,
        max_depth: Some(1),
        ..Config::default()
    };
    let mut w = vec![0.; (1 + 1 + 2 + 2) * 65 + 4];
    // Even a negative overflow, hidden by ReLU and a zero output
    // matrix, must fail. It occurs on lane 31 of tile two.
    w[63] = -f64::MAX;
    let mut bad = root(1, 2);
    bad.state[0] = 4.;
    let roots = [Root::new(0), Root::new(1)];
    let model = Recurrent::<ReLU>::new(&[root(1, 2), bad], w)?;
    let expected = Err(Error::Transition { row: 1 });
    assert_eq!(model.search(&roots, cfg), expected);
    assert_eq!(
        model.cuda(0).with_warp_dynamics().search(&roots, cfg),
        expected
    );
    let malformed = Recurrent::<ReLU>::new(&[root(1, 2)], vec![1.; 5])?;
    assert_eq!(
        malformed
            .cuda(0)
            .with_warp_dynamics()
            .search(&roots[..1], cfg),
        Err(Error::Transition { row: 0 })
    );
    Ok(())
}

#[test]
#[ignore = "rotate CUDA head schedules after compilation"]
fn compare_mlp_schedules() -> Result<(), Error> {
    for width in [16, 32, 64, 128, 256, 512] {
        compare(&head(width, width, 4)?, "mlp", width, 1024)?;
    }
    Ok(())
}
