//! Exercise the public warp adapter with an independent scalar oracle.
#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use super::*;
use crate::{Dynamics, Prediction, Request, nn::Affine};

#[path = "cooperative/head.rs"]
mod head;

struct Strided;

#[cube]
fn striped(
    first: usize,
    step: usize,
    request: Request,
    parameters: &[f64],
    parent: &[f64],
    child: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    priors: &mut [f64],
) -> (usize, f64) {
    let mut j = first;
    while j < child.len() {
        // A large coordinate on any lane can invalidate a horizon leaf.
        child[j] = parent[j] * parent[j] * 0.25 + (request.action as f64) / 128.;
        j += step;
    }
    let mut k = first;
    while k < priors.len() {
        // A sparse row is stored in packed order. The next request
        // must still name the original action, including slot 36.
        if k == 3 || k == 36 {
            priors[k] = (k + 1) as f64;
        }
        k += step;
    }
    if first == 0 {
        reward[0] = request.row as f64 + (request.action as f64) / 64.;
        reward[1] = (request.visit as f64) / 16. + (request.rollout_seed as f64) / 256.;
        value[0] = parent[64];
        value[1] = parent[31];
    }
    let mut actor = 1usize;
    if parent[0] == 0. {
        actor = 2;
    }
    // The physical CUDA binding for an empty parameter vector is padded.
    // A nonzero logical length would put this discount above one.
    let discount = 0.875 + parameters.len() as f64;
    (actor, discount)
}

#[cube]
impl Dynamics for Strided {
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        striped(
            0usize, 1usize, request, parameters, parent, child, reward, value, priors,
        )
    }
}

#[cube]
impl WarpDynamics<f64> for Strided {
    fn predict_warp(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        striped(
            UNIT_POS_PLANE as usize,
            32usize,
            request,
            parameters,
            parent,
            child,
            reward,
            value,
            priors,
        )
    }
}

fn input() -> Prediction {
    let mut p = Prediction {
        state: vec![0.; 65],
        player: 0,
        chance: false,
        value: vec![0.; 2],
        priors: vec![None; 37],
    };
    p.priors[3] = Some(0.75);
    p.priors[36] = Some(0.25);
    p
}

#[test]
fn warp_custom_matches_bounded_scalar_across_chance_and_sparse_rows() -> Result<(), Error> {
    let host = Recurrent::<Strided>::new(&[input()], vec![])?.with_chance();
    let mut roots = vec![Root::new(0); 9];
    roots[2].budget = Some(0);
    roots[3].budget = Some(1);
    roots[6].exclude.push(3);
    let cfg = Config {
        budget: 47,
        max_depth: Some(4),
        gumbel_scale: 0.,
        trace_decay: 0.625,
        rollout_seed: 573,
        ..Config::default()
    };
    let scalar = host.cuda(0);
    let warp = host.cuda(0).with_warp_dynamics();
    assert_eq!(
        scalar.workspace_bytes(&roots, cfg, 4)?,
        warp.workspace_bytes(&roots, cfg, 4)?
    );
    let reference = scalar.search_columns(&roots, cfg)?;
    let mut batch = warp.prepare(&roots, cfg)?;
    assert_eq!(batch.run_columns()?, reference);
    assert_eq!(batch.run_columns()?, reference);
    assert_eq!(warp.search_columns_bounded(&roots, cfg, 4)?, reference);
    let f32_model = warp.to_f32()?.with_compensated_backups();
    let f32_scalar = scalar.to_f32()?.with_compensated_backups();
    assert!(f32_model.user_warp.is_some());
    assert_eq!(
        f32_model.search_bounded(&roots, cfg, 2)?,
        f32_scalar.search(&roots, cfg)?
    );
    let mut bad = input();
    bad.state[61] = 1e200;
    let invalid = warp.rebind(&[input(), bad])?;
    assert!(invalid.user_warp.is_some());
    let short = Config {
        max_depth: Some(1),
        ..cfg
    };
    roots[5].state = 1;
    assert_eq!(
        invalid.search_bounded(&roots, short, 3),
        Err(Error::Transition { row: 5 })
    );
    Ok(())
}

fn affine(width: usize, actions: usize) -> Result<Recurrent<Affine>, Error> {
    let n = width + 1;
    let matrix = |len| {
        (0..len)
            .map(|i| (((i * 113 + 3) % 31) as f64 - 15.) / 1024.)
            .collect::<Vec<_>>()
    };
    let states = vec![matrix(width), vec![0.; width]];
    let mut discount = vec![0.9375; actions];
    discount[1] = 0.;
    Recurrent::from_affine(
        &states,
        &matrix(n * n * actions),
        &discount,
        &matrix(n * (actions + 1)),
    )
}

#[test]
fn warp_affine_keeps_biases_stopping_actions_and_output_order() -> Result<(), Error> {
    let cfg = Config {
        budget: 37,
        max_depth: Some(3),
        gumbel_scale: 0.,
        ..Config::default()
    };
    let roots = [Root::new(0), Root::new(1), Root::new(0)];
    for (width, actions) in [(1, 2), (31, 32), (32, 33), (33, 5), (129, 7)] {
        let model = affine(width, actions)?;
        let scalar = model.cuda(0);
        let warp = model.cuda(0).with_warp_dynamics();
        assert_eq!(scalar.search(&roots, cfg)?, warp.search(&roots, cfg)?);
        assert_eq!(
            scalar.to_f32()?.search(&roots, cfg)?,
            warp.to_f32()?.search(&roots, cfg)?
        );
    }
    Ok(())
}

#[test]
#[ignore = "rotate independent CUDA schedules after compilation"]
fn compare_affine_schedules() -> Result<(), Error> {
    for (width, rows) in [
        (4, 2048),
        (16, 2048),
        (32, 1024),
        (64, 1024),
        (128, 1024),
        (256, 1024),
        (512, 1024),
    ] {
        let model = affine(width, 4)?;
        compare(&model, "affine", width, rows)?;
    }
    Ok(())
}

fn compare<M: crate::TypedDynamics<f64> + WarpDynamics<f64>>(
    model: &Recurrent<M>,
    label: &str,
    width: usize,
    rows: usize,
) -> Result<(), Error> {
    let cfg = Config {
        budget: 16,
        max_depth: Some(4),
        ..Config::default()
    };
    let roots = vec![Root::new(0); rows];
    let scalar = model.cuda(0);
    let warp = model.cuda(0).with_warp_dynamics();
    let mut batches = [scalar.prepare(&roots, cfg)?, warp.prepare(&roots, cfg)?];
    let expected = batches[0].run_columns()?;
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..35 {
        for j in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            let actual = batches[j].run_columns()?;
            let duration = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(actual, expected);
            if i >= 2 {
                times[j].push(duration);
            }
        }
    }
    for (name, mut ms) in ["thread", "warp"].into_iter().zip(times) {
        ms.sort_unstable_by(f64::total_cmp);
        println!(
            "{label} rows={rows} width={width} schedule={name} median_ms={:.4} p95_ms={:.4}",
            ms[16], ms[31]
        );
    }
    Ok(())
}
