//! Compare the default value submission with GPU reduction at several
//! transfer sizes, using the same score decoder and eligibility mask.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "profile combined transfers at several block sizes on idle CUDA"]
#[allow(clippy::indexing_slicing)]
fn compare_transfer_sizes() -> Result<(), Error> {
    let staging = RootStaging::with_capacity(0, 96 << 20, 48);
    for (rows, actions) in [
        (8192, 16),
        (4096, 64),
        (1024, 127),
        (4096, 256),
        (1024, 512),
    ] {
        let n = rows * actions;
        let scores = (0..n)
            .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
            .collect::<Vec<_>>();
        let critic = (0..n)
            .map(|i| ((i * 31) % 1009) as f64 / 193. - 2.5)
            .collect::<Vec<_>>();
        let counts = (0..n).map(|i| 1 + (i % 999) as u32).collect::<Vec<_>>();
        let mask = (0..n).map(|i| u8::from(i % 5 != 2)).collect::<Vec<_>>();
        for rule in [Rule::Boltzmann(0.25), Rule::Visits] {
            for paired in [false, true] {
                let input = RootSlices {
                    actions,
                    scores: &scores,
                    critic: paired.then_some(critic.as_slice()),
                    visits: (rule == Rule::Visits).then_some(counts.as_slice()),
                    mask: Some(mask.as_slice()),
                };
                let limit = if n >= 1 << 20 { 256 << 10 } else { 128 << 10 };
                let auto = input.rows_per_block(rule, limit);
                let reference = input
                    .submit(&staging, auto, rule, |x| *x, |x| *x, |x| *x)?
                    .read()?;
                let mut configs = vec![("default", auto)];
                for words in [64 << 10, 128 << 10, 256 << 10, 512 << 10, n] {
                    let block = (words / actions).min(rows);
                    configs.push(("packed", block));
                    if block == rows {
                        break;
                    }
                }
                let mut runs = vec![Vec::new(); configs.len()];
                for i in 0..48 {
                    for j in 0..configs.len() {
                        let k = (i + j) % configs.len();
                        let (mode, block) = configs[k];
                        let begin = Instant::now();
                        let result = match mode {
                            "packed" => {
                                input
                                    .enqueue::<false, false>(
                                        &staging,
                                        block,
                                        rule,
                                        |x| *x,
                                        |x| *x,
                                        |x| *x,
                                    )?
                                    .0
                            }
                            _ => input.submit(&staging, block, rule, |x| *x, |x| *x, |x| *x)?,
                        }
                        .read()?;
                        let elapsed = begin.elapsed().as_secs_f64() * 1e3;
                        assert_eq!(result.as_ref().len(), rows);
                        for (x, y) in result.as_ref().iter().zip(reference.as_ref()) {
                            assert!((x - y).abs() <= 2e-12, "{x} {y}");
                        }
                        if i >= 5 {
                            runs[k].push(elapsed);
                        }
                    }
                }
                for ((mode, block), mut times) in configs.into_iter().zip(runs) {
                    times.sort_by(f64::total_cmp);
                    println!(
                        "transfer rows={rows} width={actions} rule={rule:?} paired={paired} mode={mode} block={block} median={:.4} p95={:.4}",
                        times[times.len() / 2],
                        times[(times.len() * 95).div_ceil(100) - 1]
                    );
                }
            }
        }
    }
    Ok(())
}
