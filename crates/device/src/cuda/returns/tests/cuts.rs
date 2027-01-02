//! Compare exact sweeps on the three-plane state representation.

use super::*;

fn traces(lanes: usize, steps: usize, gap: u64) -> CudaTraceBatch {
    let mut rng = arbolearn::rng::Rng::new(555);
    let n = lanes * steps;
    let mut input = Vec::with_capacity(3 * n);
    input.extend((0..n).map(|_| 2. * rng.open01() - 1.));
    input.extend((0..n).map(|i| {
        let x = rng.open01();
        if i + lanes >= n || x * (gap as f64) < 1. {
            -0.94
        } else {
            0.94
        }
    }));
    input.extend((0..n).map(|_| 2. * rng.open01() - 1.));
    CudaTraceBatch::upload(0, lanes, n, input)
}

#[test]
fn partial_and_empty_tiles_match_every_word_of_the_serial_return() -> Result<(), Error> {
    for (lanes, steps, gap) in [(3, 47, 7), (33, 549, 25), (65, 301, 1), (1, 257, u64::MAX)] {
        let mut gpu = traces(lanes, steps, gap);
        for (gamma, lambda) in [(0.97, 0.85), (0., 1.), (1., 0.)] {
            let serial = gpu.sweep::<false>(gamma, lambda, 0)?;
            for width in [1, 7, 8, 15, 16, 17, 32, 64, 257] {
                let result = gpu.sweep_group::<false>(gamma, lambda, width, 8)?;
                assert!(
                    result
                        .as_slice()
                        .iter()
                        .zip(serial.as_slice())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "timing on a dedicated GPU"]
fn compare_state_cut_tiles() -> Result<(), Error> {
    const SETTINGS: [(usize, usize); 12] = [
        (0, 8),
        (8, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (8, 8),
        (16, 8),
        (32, 8),
        (64, 8),
        (128, 8),
        (256, 8),
        (0, 0),
    ];
    for (lanes, steps) in [(8, 8192), (64, 2048), (128, 2048), (128, 1024), (256, 512)] {
        for gap in [8, 40, 128] {
            let mut gpu = traces(lanes, steps, gap);
            let serial = gpu.sweep::<false>(0.97, 0.85, 0)?;
            let mut times = vec![vec![]; SETTINGS.len()];
            for round in 0..=60 {
                for i in 0..SETTINGS.len() {
                    let k = (i + round) % SETTINGS.len();
                    let (width, group) = SETTINGS[k];
                    let t = Instant::now();
                    let out = if group == 0 {
                        gpu.predicted = None;
                        gpu.verify::<false, true>(0.97, 0.85, 256)?
                    } else {
                        gpu.sweep_group::<false>(0.97, 0.85, width, group)?
                    };
                    let elapsed = t.elapsed().as_secs_f64() * 1e6;
                    if round > 0 {
                        times[k].push(elapsed);
                    } else {
                        assert_eq!(out.as_slice(), serial.as_slice());
                    }
                }
            }
            print!("split {steps}x{lanes} gap={gap} detected={}", gpu.split);
            for (mut v, (width, group)) in times.into_iter().zip(SETTINGS) {
                v.sort_by(f64::total_cmp);
                print!(" {width}-{group}={:.1}/{:.1}", (v[29] + v[30]) / 2., v[56]);
            }
            println!();
        }
    }
    Ok(())
}

#[test]
fn split_state_schedule_matches_across_both_size_thresholds() -> Result<(), Error> {
    for (lanes, steps) in [(64, 1023), (64, 1024), (97, 2702), (128, 2048), (129, 2049)] {
        let mut gpu = traces(lanes, steps, 8);
        assert!(gpu.split);
        let serial = gpu.sweep_group::<false>(0.97, 0.85, 0, 1)?;
        let result = gpu.evaluate::<false>(0.97, 0.85)?;
        assert_eq!(serial.as_slice().len(), result.as_slice().len());
        assert!(
            result
                .as_slice()
                .iter()
                .zip(serial.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}
