//! Measure block size with fixed predictions and a real tree at every lane.
//! Only change traversal launches. Keep the callback kernel unchanged.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]
use super::*;
use crate::{Dynamics, Prediction, Request};
use std::time::Instant;

struct Toy;

#[cube]
impl Dynamics for Toy {
    #[allow(
        clippy::manual_is_multiple_of,
        reason = "CubeCL uses the remainder operator"
    )]
    fn step(
        request: Request,
        _parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        _reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let x = (parent[0] as usize * 17 + request.action + request.row) % 113;
        child[0] = x as f64;
        value[0] = (x as f64 - 56.) / 64.;
        value[1] = -value[0];
        for i in 0..priors.len() {
            if priors.len() < 16 || (x + i) % 7 == 0 {
                priors[i] = ((x + i * 3) % 13 + 1) as f64;
            }
        }
        (x % 2, 1.)
    }
}

#[test]
#[ignore = "CUDA traversal latency across thread block sizes"]
fn compare_traversal_blocks() {
    println!();
    const BLOCKS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    for (width, budget, batches) in [
        (65, 32, &[32, 128, 256, 512, 1024, 4096][..]),
        (4, 16, &[64, 139, 512, 2048, 8192][..]),
    ] {
        let input = Prediction {
            state: vec![1.],
            player: 0,
            chance: false,
            value: vec![0., 0.],
            priors: (0..width)
                .map(|i| (width < 16 || i % 7 == 0).then_some((i + 1) as f64))
                .collect(),
        };
        let model = Recurrent::<Toy>::new(&[input], vec![])
            .unwrap()
            .into_f32()
            .unwrap()
            .into_cuda(0);
        let batch = model.batched();
        for &rows in batches {
            let config = Config {
                budget,
                ..Config::default()
            };
            let mut search = batch.prepare(&vec![Root::new(0); rows], config).unwrap();
            let mut predict = |b: &CudaExpansion<'_>| model.predict_batch(b);
            let expected = search.run_columns(&mut predict).unwrap();
            for block in BLOCKS {
                search.launch_sized(&mut predict, block).unwrap();
                let got: Columns = search.batch.read().unwrap();
                assert_eq!(got, expected);
            }
            let mut elapsed = BLOCKS.map(|_| Vec::new());
            for i in 0..35 {
                for offset in 0..BLOCKS.len() {
                    let slot = (i + offset) % BLOCKS.len();
                    let now = Instant::now();
                    search.launch_sized(&mut predict, BLOCKS[slot]).unwrap();
                    let actions = search.batch.action_column().read().unwrap();
                    elapsed[slot].push(now.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(actions, expected.action);
                }
            }
            for (block, mut times) in BLOCKS.into_iter().zip(elapsed) {
                times.sort_unstable_by(f64::total_cmp);
                println!(
                    "traversal rows={rows} width={width} budget={budget} block={block} ms={:.4} p95={:.4}",
                    times[17], times[33],
                );
            }
        }
    }
}
