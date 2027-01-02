//! Compare lane-zero and cooperative selection inside the same
//! transition kernel, including reuse of a dirty workspace.

use super::*;
use crate::{Columns, Transform, nn::Latent};
use arbolearn::rl::{
    Discrete,
    latent::{Shape, Weights},
};

fn network(actions: usize, tied: bool) -> Result<Recurrent<Latent>, Error> {
    let shape = Shape::gated(3, 65, actions).unwrap();
    let params = (0..shape.parameters())
        .map(|i| {
            if tied {
                0.
            } else {
                ((i * 53 % 89) as f32 - 44.) * 0.002
            }
        })
        .collect();
    let weights = Weights::new(shape, params).unwrap();
    let state = weights.encode(&[1., 0.25, -0.5], None).unwrap();
    let observation = Discrete::new(state, (0..actions).collect::<Vec<_>>());
    Recurrent::from_latent(&weights, &[observation], 0.97)
}

fn check<F: Precision + Float + CubeElement>(
    model: CudaModel<'_, Latent, F>,
    roots: &[Root],
    cfg: Config,
    groups: usize,
) -> Result<(), Error> {
    let model = model.with_schedule(LatentSchedule::Warp)?;
    let batch = model.prepare(roots, cfg)?;
    batch.warp(4, 0);
    let expected: Columns = batch.batch.read()?;
    for warps in [1, 4] {
        batch.warp(warps, groups);
        let actual: Columns = batch.batch.read()?;
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[test]
fn wide_tracking_preserves_scores_ties_and_original_action_order() -> Result<(), Error> {
    for actions in [16usize, 32, 33, 64, 65, 97, 128] {
        let mut roots = vec![Root::new(0); 7];
        for (i, r) in roots.iter_mut().enumerate() {
            r.budget = Some([0, 1, 9, 41, 128, 211, 451][i]);
            r.seed = Some(937 + i as u64);
            r.exclude.push((i * 31) % actions);
        }
        for tied in [false, true] {
            let cfg = Config {
                budget: 451,
                root: Some(RootPolicy::Halving { candidates: 3 }),
                max_depth: Some(if tied { 2 } else { 4 }),
                transform: if tied {
                    Transform::Gumbel
                } else {
                    Transform::Standardized
                },
                gumbel_scale: if tied { 0. } else { 0.5 },
                ..Config::default()
            };
            let host = network(actions, tied)?;
            check(host.cuda(0), &roots, cfg, actions.div_ceil(32))?;
            check(
                host.into_f32()?.with_compensated_backups().into_cuda(0),
                &roots,
                cfg,
                actions.div_ceil(32),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "compare CUDA warp allocations on a dedicated device"]
#[allow(clippy::indexing_slicing)]
fn compare_wide_warps() -> Result<(), Error> {
    for (actions, rows, visits, depth) in [
        (65usize, 16, 800, 2),
        (65, 64, 800, 2),
        (32, 128, 256, 2),
        (17, 256, 128, 2),
        (16, 512, 64, 4),
    ] {
        let model = network(actions, false)?
            .into_cuda(0)
            .with_schedule(LatentSchedule::Warp)?;
        let roots = vec![Root::new(0); rows];
        let cfg = Config {
            budget: visits,
            max_depth: Some(depth),
            root: Some(RootPolicy::Halving { candidates: 4 }),
            ..Config::default()
        };
        let batch = model.prepare(&roots, cfg)?;
        let groups = actions.div_ceil(32);
        let modes = [(4, 0), (1, 0), (4, groups), (1, groups)];
        let mut times: [Vec<f64>; 4] = Default::default();
        batch.warp(4, 0);
        let expected: Columns = batch.batch.read()?;
        for round in 0..36 {
            for j in 0..modes.len() {
                let k = (j + round) % modes.len();
                let start = Instant::now();
                batch.warp(modes[k].0, modes[k].1);
                let result: Columns = batch.batch.read()?;
                let cost = start.elapsed().as_secs_f64() * 1000.;
                if round >= 4 {
                    times[k].push(cost);
                }
                assert_eq!(result, expected);
            }
        }
        print!("wide {actions}x{rows}x{visits}");
        for ((w, g), mut t) in modes.into_iter().zip(times) {
            t.sort_unstable_by(f64::total_cmp);
            print!(" {w}-{g}={:.3}/{:.3}", (t[15] + t[16]) * 0.5, t[30]);
        }
        println!();
    }
    Ok(())
}
