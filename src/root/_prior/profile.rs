//! Run the same projection with and without the relative entropy charge.

#![allow(clippy::indexing_slicing)]

use super::*;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "time complete reads on one idle CPU with --release"]
fn profile_constrained_read() -> Result<(), Error> {
    const SAMPLES: usize = 41;
    for n in [2, 5, 8, 31, 64, 256] {
        let q: Vec<_> = (0..n).map(|i| (i as f64 - 3.) / n as f64).collect();
        let prior: Vec<_> = (0..n).map(|i| (1 + 37 * i % 101) as f64).collect();
        let mut out = vec![0.; n];
        let mut expected = vec![0.; n];
        let count = 2 + 1900 / n;
        for cap in [0.04, 1e-6, 1e-15] {
            if cap != 0.04 && n != 8 && n != 64 {
                continue;
            }
            for rule in [PriorUpdate::new(3.), PriorUpdate::reverse_kl(3.)] {
                let step = rule.with_max_kl(cap);
                let priced = step.with_value(PriorValue::Soft);
                let value = step.write_targets(&q, &prior, &mut expected)?;
                let (adjusted, cost) = priced.write_priced_targets(&q, &q, &prior, &mut out)?;
                assert_eq!(out, expected);
                assert_eq!(adjusted, value - cost.units().0);
                let mut times = [[0u128; SAMPLES]; 2];
                for i in 0..SAMPLES + 2 {
                    for k in [i % 2, 1 - i % 2] {
                        let update = if k == 0 { step } else { priced };
                        let start = Instant::now();
                        for _ in 0..count {
                            let v = black_box(update).write_targets(
                                black_box(&q),
                                black_box(&prior),
                                black_box(&mut out),
                            )?;
                            black_box(v);
                        }
                        let ns = start.elapsed().as_nanos();
                        if i >= 2 {
                            times[k][i - 2] = ns / count as u128;
                        }
                        assert_eq!(out, expected);
                    }
                }
                let [plain, charged] = times.map(|mut samples| {
                    samples.sort_unstable();
                    samples[SAMPLES / 2]
                });
                println!(
                    "actions={n} cap={cap:e} direction={:?} plain_ns={plain} charged_ns={charged}",
                    rule.direction,
                );
            }
        }
    }
    Ok(())
}
