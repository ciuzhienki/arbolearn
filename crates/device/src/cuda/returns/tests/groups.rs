//! Compare independent load groups against the one-step recurrence.

use super::*;

#[test]
fn whole_lanes_keep_every_bit_including_partial_groups() -> Result<(), Error> {
    for (lanes, steps) in [(1, 1), (3, 7), (3, 8), (7, 31), (7, 32), (65, 269)] {
        for gap in [13, usize::MAX] {
            let mut gpu = data(lanes, steps, gap).cuda(0);
            for (g, l) in [(0.97, 0.85), (1., 1.), (0.5, 0.)] {
                let serial = gpu.sweep_group::<false>(g, l, 0, 1)?;
                let full = gpu.sweep_group::<false>(g, l, 0, 8)?;
                assert!(
                    full.as_slice()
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
#[ignore = "release CUDA timings for whole lanes, segments and verified tiles"]
#[allow(clippy::indexing_slicing)]
fn compare_lane_groups() -> Result<(), Error> {
    for (lanes, steps, gap) in [
        (64, 128, 29),
        (128, 256, 23),
        (256, 512, usize::MAX),
        (1024, 128, 19),
        (8, 8192, 37),
        (128, 2048, 23),
        (128, 2048, usize::MAX),
    ] {
        let mut gpu = data(lanes, steps, gap).cuda(0);
        let reference = gpu.sweep_group::<false>(0.97, 0.85, 0, 1)?;
        let (g, l) = (0.97, 0.85);
        let mut times: [Vec<f64>; 6] = Default::default();
        for round in 0..=31 {
            for slot in [0, 1, 5, 2, 4, 3] {
                let k = (slot + round) % 6;
                if (k == 4 && !gpu.split) || (k == 5 && steps < 1024) {
                    continue;
                }
                let start = Instant::now();
                let output = match k {
                    4 => gpu.sweep::<false>(g, l, TILE)?,
                    5 => {
                        gpu.predicted = None;
                        gpu.verify::<false, true>(g, l, 256)?
                    }
                    _ => gpu.sweep_group::<false>(g, l, 0, [1, 4, 8, 16][k])?,
                };
                let us = start.elapsed().as_secs_f64() * 1e6;
                assert_eq!(output.as_slice(), reference.as_slice());
                if round > 0 {
                    times[k].push(us);
                }
            }
        }
        for (k, mut series) in times.into_iter().enumerate() {
            if series.is_empty() {
                continue;
            }
            series.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "lane_group lanes={lanes} steps={steps} split={} mode={k} median_us={:.1} p95_us={:.1}",
                gpu.split, series[15], series[29]
            );
        }
    }
    Ok(())
}
