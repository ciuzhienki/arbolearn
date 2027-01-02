//! Time the Rust API directly. Work issued during submission may overlap
//! the host and device portions. The read waits for all remaining work.

use super::*;
use std::time::Instant;

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples.get(samples.len() / 2).copied().unwrap_or_default()
}

#[test]
#[ignore = "paired phase timings on an otherwise idle CUDA device"]
fn compare_root_value_phases() -> Result<(), Error> {
    const ROWS: usize = 4096;
    const REPEAT: usize = 57;
    let staging = RootStaging::with_capacity(0, 64 << 20, 24);
    println!();
    for actions in [64, 256, 512] {
        let n = ROWS * actions;
        let q: Vec<_> = (0..n)
            .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
            .collect();
        let counts: Vec<_> = (0..n).map(|i| (i % 13) as u32).collect();
        let mask: Vec<_> = (0..n).map(|i| i % 5 != 2).collect();
        for rule in [
            Rule::Visits,
            Rule::EpsilonGreedy(0.25),
            Rule::Boltzmann(0.25),
        ] {
            let visits = (rule == Rule::Visits).then_some(counts.as_slice());
            let mut batch = CudaRootBatch::from_scores(actions, &q, visits, Some(&mask), 0)?;
            let input = RootSlices {
                actions,
                scores: &q,
                critic: None,
                visits,
                mask: Some(mask.as_slice()),
            };
            let rows = input.rows_per_block(rule, 256 * 1024);
            let mut capture = Vec::with_capacity(REPEAT);
            let mut wait = Vec::with_capacity(REPEAT);
            let mut total = Vec::with_capacity(REPEAT);
            let mut ready = Vec::with_capacity(REPEAT);
            for i in 0..REPEAT + 3 {
                let start = Instant::now();
                let pending =
                    input.submit(&staging, rows, rule, |&x| x, |&n| n, |&m| u8::from(m))?;
                let queued = Instant::now();
                let values = pending.read()?;
                let finished = Instant::now();
                let resident = batch.read_values(rule)?;
                let end = Instant::now();
                assert_eq!(values.as_ref().len(), ROWS);
                assert_eq!(resident.as_ref().len(), ROWS);
                for (x, y) in values.as_ref().iter().zip(resident.as_ref()) {
                    assert!((x - y).abs() <= 2e-12);
                }
                if i >= 3 {
                    capture.push((queued - start).as_secs_f64() * 1e3);
                    wait.push((finished - queued).as_secs_f64() * 1e3);
                    total.push((finished - start).as_secs_f64() * 1e3);
                    ready.push((end - finished).as_secs_f64() * 1e3);
                }
            }
            println!(
                "roots={ROWS} actions={actions} rule={rule:?} submit_ms={:.4} wait_ms={:.4} fresh_ms={:.4} ready_ms={:.4}",
                median(&mut capture),
                median(&mut wait),
                median(&mut total),
                median(&mut ready)
            );
        }
    }
    Ok(())
}

// Compare full column upload with a reduction on the host. Alternate
// order and include the wait for the output in both fresh timings.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "requires AVX-512 and an idle CUDA device"]
#[allow(clippy::indexing_slicing)]
fn compare_soft_transfers() -> Result<(), Error> {
    const RULE: Rule = Rule::Boltzmann(0.25);
    const DOUBLES: usize = 256 * 1024;
    const RUNS: usize = 63;
    let staging = RootStaging::with_capacity(0, 96 << 20, 32);
    for (rows, actions) in [
        (4096, 64),
        (16384, 64),
        (8192, 128),
        (1024, 512),
        (4096, 256),
        (4096, 512),
        (8192, 512),
    ] {
        let n = rows * actions;
        let scores: Vec<_> = (0..n)
            .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
            .collect();
        let payoff: Vec<_> = (0..n)
            .map(|i| ((i * 31) % 1009) as f64 / 193. - 2.5)
            .collect();
        let mask: Vec<_> = (0..n).map(|i| u8::from(i % 5 != 2)).collect();
        for critic in [None, Some(payoff.as_slice())] {
            let input = RootSlices {
                actions,
                scores: &scores,
                critic,
                visits: None::<&[u32]>,
                mask: Some(mask.as_slice()),
            };
            let capture = |r: Range<usize>| {
                let range = r.start * actions..r.end * actions;
                let s = &scores[range.clone()];
                let m = &mask[range.clone()];
                if let Some(q) = critic {
                    staging.masked_pair(actions, s, &q[range], m, |x| *x, |m| *m != 0)
                } else {
                    staging.masked(actions, s, m, None, |x| *x, |m| *m != 0)
                }
            };
            let mut resident = capture(0..rows)?.upload(0);
            let reference = resident.read_values(RULE)?;
            let mut results = [([0.; RUNS], [0.; RUNS], [0.; RUNS]); 3];
            for i in 0..RUNS + 3 {
                for j in 0..3 {
                    let k = (i + j) % 3;
                    let start = Instant::now();
                    let pending = match k {
                        0 => Some(CudaRootValues::from_blocks(
                            actions,
                            rows,
                            DOUBLES / actions,
                            0,
                            RULE,
                            capture,
                        )?),
                        1 => {
                            let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
                            let output = Buffer::allocate::<f64>(&client, rows);
                            let stream =
                                lanes::Stream::supported(&input, RULE, DOUBLES / lanes::FIELDS)
                                    .ok_or(Error::Config)?;
                            Some(stream.submit(&staging, client, output, |x| *x, |x| *x, |x| *x)?)
                        }
                        _ => None,
                    };
                    let queued = Instant::now();
                    let values = match pending {
                        Some(output) => output.read()?,
                        None => resident.read_values(RULE)?,
                    };
                    let end = Instant::now();
                    assert_eq!(values.as_ref().len(), rows);
                    for (x, y) in values.as_ref().iter().zip(reference.as_ref()) {
                        assert!((x - y).abs() <= 2e-12, "{x} {y}");
                    }
                    if i >= 3 {
                        let (submit, wait, total) = &mut results[k];
                        submit[i - 3] = (queued - start).as_secs_f64() * 1e3;
                        wait[i - 3] = (end - queued).as_secs_f64() * 1e3;
                        total[i - 3] = (end - start).as_secs_f64() * 1e3;
                    }
                }
            }
            for (mode, (mut submit, mut wait, mut total)) in
                ["direct", "compact", "resident"].into_iter().zip(results)
            {
                println!(
                    "soft roots={rows} actions={actions} paired={} mode={mode} submit={:.4} wait={:.4} median={:.4} p95={:.4}",
                    critic.is_some(),
                    median(&mut submit),
                    median(&mut wait),
                    median(&mut total),
                    total[(RUNS * 95).div_ceil(100) - 1]
                );
            }
        }
    }
    Ok(())
}

// Synchronous boundaries expose the individual costs. Also time the
// ordinary path because separate waits can change the total substantially.
#[test]
#[ignore = "compare staged input, upload, kernel, readback and overlapped submissions"]
#[allow(clippy::indexing_slicing)]
fn compare_short_transfers() -> Result<(), Error> {
    use crate::cuda::fence;

    let staging = RootStaging::with_capacity(0, 64 << 20, 24);
    for (rows, actions) in [
        (16384, 8),
        (8192, 16),
        (4096, 24),
        (2048, 31),
        (8192, 32),
        (4096, 64),
    ] {
        let n = rows * actions;
        let scores = (0..n)
            .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
            .collect::<Vec<_>>();
        let critic = (0..n)
            .map(|i| ((i * 31) % 1009) as f64 / 193. - 2.5)
            .collect::<Vec<_>>();
        let mask = (0..n).map(|i| u8::from(i % 5 != 2)).collect::<Vec<_>>();
        let counts = (0..n).map(|i| (1 + i % 999) as u32).collect::<Vec<_>>();
        for rule in [Rule::Visits, Rule::Boltzmann(0.25)] {
            let input = RootSlices {
                actions,
                scores: &scores,
                critic: Some(&critic),
                visits: (rule == Rule::Visits).then_some(counts.as_slice()),
                mask: Some(&mask),
            };
            let capture = || {
                let read = |x: &f64| *x;
                let enabled = |m: &u8| *m != 0;
                if rule == Rule::Visits {
                    staging
                        .masked_critic(actions, &scores, &critic, &mask, read, enabled)?
                        .with_visits_from(&counts, |x| *x)
                } else {
                    staging.masked_pair(actions, &scores, &critic, &mask, read, enabled)
                }
            };
            let mut phases = [
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ];
            for i in 0..68 {
                let start = Instant::now();
                let host = capture()?;
                let packed = Instant::now();
                let mut batch = host.upload(0);
                batch.retire_previous()?;
                let mut handles = vec![batch.scores.handle.clone()];
                if let Some(selector) = &batch.selector {
                    handles.push(selector.handle.clone());
                }
                if batch.counts.len > 0 {
                    handles.push(batch.counts.handle.clone());
                }
                fence::wait(&batch.client, handles)?;
                let uploaded = Instant::now();
                batch.launch(rule, true)?;
                fence::wait(
                    &batch.client,
                    [batch.value.handle.clone(), batch.policy.handle.clone()],
                )?;
                let computed = Instant::now();
                let (policy, value) = batch.download(true)?;
                let read = Instant::now();
                let together = capture()?.upload(0).read(rule)?;
                let done = Instant::now();
                let pending = input.submit(&staging, rows, rule, |x| *x, |n| *n, |m| *m)?;
                let queued = Instant::now();
                let reduced = pending.read()?;
                let end = Instant::now();
                assert_eq!(value.as_ref(), together.value.as_ref());
                assert_eq!(
                    policy.ok_or(Error::Dimensions)?.as_ref(),
                    together.policy.as_ref()
                );
                for (x, y) in reduced.as_ref().iter().zip(value.as_ref()) {
                    assert!((x - y).abs() <= 2e-12);
                }
                if i >= 5 {
                    let times = [start, packed, uploaded, computed, read, done, queued, end];
                    for (samples, w) in phases.iter_mut().zip(times.windows(2)) {
                        samples.push((w[1] - w[0]).as_secs_f64() * 1e3);
                    }
                }
            }
            let [pack, upload, compute, download, full, submit, wait] =
                phases.map(|mut s| median(&mut s));
            println!(
                "rows={rows} width={actions} rule={rule:?} pack_ms={pack:.4} upload_ms={upload:.4} compute_ms={compute:.4} download_ms={download:.4} full_ms={full:.4} submit_ms={submit:.4} wait_ms={wait:.4}"
            );
        }
    }
    Ok(())
}
