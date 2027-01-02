//! Separate kernel submission and completion from allocation. The scratch
//! case overwrites both outputs and cannot substitute for a returned batch.

use super::*;
use crate::cuda::Buffer;
use std::time::Instant;
mod delivery;
mod soft;

#[derive(Clone, Copy, Debug)]
enum Layout {
    Snapshot,
    Exclusive,
    Handoff,
    Direct,
    Scratch,
    Split,
    Packed,
    Read,
}

impl CudaRootBatch {
    fn allocate_pair(&mut self, layout: Layout) -> Result<(), Error> {
        let c = &self.client;
        let n = self.scores.len;
        let rows = self.value.len;
        match layout {
            Layout::Split | Layout::Read => {
                self.policy = Buffer::allocate::<f64>(c, n);
                self.value = Buffer::allocate::<f64>(c, rows);
            }
            Layout::Packed => {
                let output = Buffer::allocate::<f64>(c, n + rows);
                self.policy = output.section::<f64>(0, n)?;
                self.value = output.section::<f64>(n, rows)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn timed_pair(&mut self, rule: Rule, layout: Layout) -> Result<[f64; 3], Error> {
        let start = Instant::now();
        if matches!(layout, Layout::Direct) {
            let b = self.enqueue(self.requested(rule)?)?;
            let queued = start.elapsed().as_secs_f64();
            let fence = self
                .client
                .sync_buffers([&b.policy.handle, &b.value.handle]);
            let submitted = start.elapsed().as_secs_f64();
            cubecl::future::block_on(fence).map_err(|e| Error::Device(e.to_string()))?;
            let total = start.elapsed().as_secs_f64();
            drop(b);
            return Ok([queued, submitted - queued, total]);
        }
        if matches!(layout, Layout::Handoff) {
            let client = self.client.clone();
            // Keep the queue together through the last launch. Only wait
            // on the caller after the worker has recorded its event.
            let (frozen, fence) = client
                .exclusive(|| -> Result<_, Error> {
                    let b = self.enqueue(self.requested(rule)?)?;
                    let fence = client.sync_buffers([&b.policy.handle, &b.value.handle]);
                    Ok((b, fence))
                })
                .map_err(|e| Error::Device(e.to_string()))??;
            let handoff = start.elapsed().as_secs_f64();
            cubecl::future::block_on(fence).map_err(|e| Error::Device(e.to_string()))?;
            let total = start.elapsed().as_secs_f64();
            drop(frozen);
            return Ok([0., handoff, total]);
        }
        if matches!(layout, Layout::Snapshot | Layout::Exclusive) {
            let frozen = if matches!(layout, Layout::Exclusive) {
                self.client
                    .clone()
                    .exclusive(|| self.prepare(rule))
                    .map_err(|e| Error::Device(e.to_string()))??
            } else {
                self.prepare(rule)?
            };
            let total = start.elapsed().as_secs_f64();
            drop(frozen);
            return Ok([0., 0., total]);
        }
        self.allocate_pair(layout)?;
        let queued = start.elapsed().as_secs_f64();
        self.launch(rule, true)?;
        let submitted = start.elapsed().as_secs_f64();
        if matches!(layout, Layout::Read) {
            // A read exercises a different completion path. Still check both
            // outputs, including runtime errors. No result depends on a sample.
            self.client
                .read(vec![
                    self.policy.section::<f64>(0, 1)?.handle,
                    self.value.section::<f64>(0, 1)?.handle,
                ])
                .map_err(|e| Error::Device(e.to_string()))?;
        } else {
            cubecl::future::block_on(
                self.client
                    .sync_buffers([&self.policy.handle, &self.value.handle]),
            )
            .map_err(|err| Error::Device(err.to_string()))?;
        }
        Ok([queued, submitted - queued, start.elapsed().as_secs_f64()])
    }
}

#[test]
#[ignore = "compare allocation and synchronization on an idle CUDA device"]
fn compare_policy_snapshots() -> Result<(), Error> {
    const KINDS: [Layout; 8] = [
        Layout::Snapshot,
        Layout::Exclusive,
        Layout::Handoff,
        Layout::Direct,
        Layout::Scratch,
        Layout::Split,
        Layout::Packed,
        Layout::Read,
    ];
    const REPEATS: usize = 95;
    for (rows, actions) in [(4096, 24), (2048, 31), (4096, 64), (4096, 256), (1024, 512)] {
        let make_batch = || pair(rows, actions);
        let mut results = Vec::new();
        for layout in KINDS {
            results.push((layout, make_batch()?, Vec::with_capacity(REPEATS)));
        }
        for rule in [
            Rule::Visits,
            Rule::Argmax,
            Rule::GREEDY,
            Rule::Boltzmann(0.25),
        ] {
            let reference = make_batch()?.run(rule)?;
            for (layout, batch, times) in &mut results {
                times.clear();
                batch.timed_pair(rule, *layout)?;
                let (p, v) = batch.download(true)?;
                assert_eq!(p.unwrap().as_slice(), reference.policy);
                assert_eq!(v.as_slice(), reference.value);
            }
            for i in 0..REPEATS {
                results.rotate_left(1 + ((i / KINDS.len()) % (KINDS.len() - 1)));
                for (layout, batch, timings) in &mut results {
                    timings.push(batch.timed_pair(rule, *layout)?);
                }
            }
            for (layout, _, times) in &results {
                let quantile = |col: usize, part: usize| {
                    let mut values: Vec<_> = times.iter().map(|row| row[col] * 1e6).collect();
                    values.sort_by(f64::total_cmp);
                    values[REPEATS * part / 100]
                };
                println!(
                    "snap_{rows}x{actions} {rule:?} {layout:?} alloc_us={:.2} queue_us={:.2} total_us={:.2} p95_us={:.2}",
                    quantile(0, 50),
                    quantile(1, 50),
                    quantile(2, 50),
                    quantile(2, 95),
                );
            }
        }
    }
    Ok(())
}

fn pair(rows: usize, actions: usize) -> Result<CudaRootBatch, Error> {
    let n = rows * actions;

    let q = (0..n)
        .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
        .collect();
    let critic = (0..n).map(|i| ((i * 29) % 113) as f64 / 53. - 1.).collect();
    let counts = (0..n).map(|i| (i % 13) as u32).collect();
    let mask: Vec<_> = (0..n).map(|i| i % 5 != 2).collect();
    CudaRootBatch::from_owned_pair(actions, q, critic, Some(counts), Some(&mask), 0)
}

// GPU-only timing loops can keep the runtime thread active throughout.
// Reading and checking the results between calls changes that workload.
// Keep the simulated idle interval strictly outside each measurement.
#[test]
#[ignore = "measure the effect of host delay before a synchronized readout"]
fn profile_policy_gaps() -> Result<(), Error> {
    const REPEATS: usize = 61;
    let short = &[Rule::Argmax, Rule::Visits, Rule::GREEDY][..];
    for (rows, width, rules) in [
        (2048, 31, short),
        (4096, 64, short),
        (4096, 256, &[Rule::Boltzmann(0.25)]),
    ] {
        for &rule in rules {
            let mut batch = pair(rows, width)?;
            let client = batch.client.clone();
            let expected = batch.run(rule)?;
            let mut results = Vec::new();
            for layout in [
                None,
                Some(Layout::Snapshot),
                Some(Layout::Exclusive),
                Some(Layout::Handoff),
                Some(Layout::Direct),
            ] {
                for gap in [0, 250, 2000] {
                    results.push((layout, gap, Vec::with_capacity(REPEATS)));
                }
            }
            for round in 0..3 + REPEATS {
                results.rotate_left(1 + round % 5);
                for (layout, gap, times) in &mut results {
                    // Check the actual layout once before timing it. The
                    // final download alone would only test the last one.
                    if round == 0
                        && *gap == 0
                        && let Some(kind) = layout
                    {
                        batch.timed_pair(rule, *kind)?;
                        let (p, v) = batch.download(true)?;
                        assert_eq!(p.ok_or(Error::Dimensions)?.as_slice(), expected.policy);
                        assert_eq!(v.as_slice(), expected.value);
                    }
                    // Let each zero-gap case follow an identical warm call.
                    let _ = batch.timed_pair(rule, Layout::Snapshot)?;
                    if *gap > 0 {
                        std::thread::sleep(std::time::Duration::from_micros(*gap));
                    }
                    let t = if let Some(kind) = layout {
                        batch.timed_pair(rule, *kind)?[2]
                    } else {
                        let start = Instant::now();
                        cubecl::future::block_on(client.sync_buffers([&batch.scores.handle]))
                            .map_err(|e| Error::Device(e.to_string()))?;
                        start.elapsed().as_secs_f64()
                    };
                    if round >= 3 {
                        times.push(t * 1e6);
                    }
                }
            }
            let result = batch.run(rule)?;
            assert_eq!(result.policy, expected.policy);
            assert_eq!(result.value, expected.value);
            for (layout, gap, mut times) in results {
                times.sort_by(f64::total_cmp);
                println!(
                    "gap_us={gap} rows={rows} width={width} {rule:?} {layout:?} median_us={:.2} p95_us={:.2}",
                    times[REPEATS / 2],
                    times[REPEATS * 95 / 100]
                );
            }
        }
    }
    Ok(())
}

// Distinguish time spent obtaining a fence from the caller's time
// waiting on it. Empty sync captures runtime and driver overhead.
#[test]
#[ignore = "compare host handoff, device wait and grouped policies after an idle interval"]
fn profile_policy_barrier() -> Result<(), Error> {
    const REPEATS: usize = 67;
    let mut batch = pair(4096, 64)?;
    let rules = [Rule::Argmax, Rule::Visits, Rule::GREEDY];
    let expected = rules.map(|rule| batch.run(rule).unwrap());
    for gap in [0, 2000] {
        for n in [0, 1, 3] {
            let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for i in 0..3 + REPEATS {
                if gap > 0 {
                    std::thread::sleep(std::time::Duration::from_micros(gap));
                }
                let begin = Instant::now();
                let snapshots = rules[..n]
                    .iter()
                    .map(|&r| batch.enqueue(r))
                    .collect::<Result<Vec<_>, _>>()?;
                let queued = begin.elapsed().as_secs_f64();
                let result = if n == 0 {
                    batch.client.sync_buffers([&batch.scores.handle])
                } else {
                    batch.client.sync_buffers(
                        snapshots
                            .iter()
                            .flat_map(|b| [&b.policy.handle, &b.value.handle]),
                    )
                };
                let handoff = begin.elapsed().as_secs_f64();
                cubecl::future::block_on(result).map_err(|e| Error::Device(e.to_string()))?;
                let total = begin.elapsed().as_secs_f64();
                if i >= 3 {
                    for (values, elapsed) in
                        samples
                            .iter_mut()
                            .zip([queued, handoff - queued, total - handoff, total])
                    {
                        values.push(elapsed * 1e6);
                    }
                }
                if i == REPEATS + 2 {
                    for (actual, want) in snapshots.iter().zip(&expected) {
                        let actual = actual.read()?;
                        assert_eq!(actual.policy.as_ref(), want.policy);
                        assert_eq!(actual.value.as_ref(), want.value);
                    }
                }
            }
            for phase in &mut samples {
                phase.sort_by(f64::total_cmp);
            }
            let [launch, submit, wait, total] = samples;
            println!(
                "idle_us={gap} policies={n} submit_us={:.2} handoff_us={:.2} wait_us={:.2} total_us={:.2} p95_us={:.2}",
                launch[REPEATS / 2],
                submit[REPEATS / 2],
                wait[REPEATS / 2],
                total[REPEATS / 2],
                total[REPEATS * 95 / 100]
            );
        }
    }
    Ok(())
}

// Measure the queue without running GPU work, then measure the same
// barrier from the worker. Distinguish wake-up from launch and device time.
#[test]
#[ignore = "isolate the runtime queue after short idle periods"]
fn profile_policy_wake() -> Result<(), Error> {
    const N: usize = 81;
    let mut batch = pair(4096, 64)?;
    let _ = batch.run(Rule::Argmax)?;
    let client = batch.client.clone();
    let mut results = Vec::new();
    for gap in [0, 100, 500, 2000] {
        for op in ["no-op", "barrier", "argmax"] {
            let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for i in 0..N + 3 {
                if gap != 0 {
                    std::thread::sleep(std::time::Duration::from_micros(gap));
                }
                let start = Instant::now();
                let (inbound, submitted, completed) = client
                    .exclusive(|| -> Result<_, Error> {
                        let arrived = Instant::now();
                        if op == "argmax" {
                            batch.submit(Rule::Argmax, true)?;
                        }
                        let fence = match op {
                            "argmax" => Some(
                                client.sync_buffers([&batch.policy.handle, &batch.value.handle]),
                            ),
                            "barrier" => Some(client.sync_buffers([&batch.scores.handle])),
                            _ => None,
                        };
                        let queued = Instant::now();
                        if let Some(fence) = fence {
                            cubecl::future::block_on(fence)
                                .map_err(|e| Error::Device(e.to_string()))?;
                        }
                        Ok((arrived, queued, Instant::now()))
                    })
                    .map_err(|e| Error::Device(e.to_string()))??;
                let end = Instant::now();
                if i >= 3 {
                    for (dst, elapsed) in samples.iter_mut().zip([
                        inbound - start,
                        submitted - inbound,
                        completed - submitted,
                        end - completed,
                        end - start,
                    ]) {
                        dst.push(elapsed.as_secs_f64() * 1e6);
                    }
                }
            }
            for phase in &mut samples {
                phase.sort_by(f64::total_cmp);
            }
            let p95 = samples[4][N * 95 / 100];
            results.push((gap, op, samples.map(|phase| phase[N / 2]), p95));
        }
    }
    for (gap, op, [wake, inside, wait, reply, total], p95) in results {
        println!(
            "wake_gap={gap} op={op} enter_us={wake:.2} submit_us={inside:.2} wait_us={wait:.2} return_us={reply:.2} total_us={total:.2} p95_us={p95:.2}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "compare resident paired distributions with and without the short-row pass"]
#[allow(clippy::indexing_slicing)]
fn compare_policy_widths() -> Result<(), Error> {
    use crate::cuda::targets::Mean;
    for (rows, width) in [(16384, 8), (8192, 16), (4096, 24), (2048, 31), (4096, 32)] {
        let mut batch = pair(rows, width)?;
        for rule in [
            Rule::Boltzmann(0.25),
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.1),
            Rule::Visits,
        ] {
            let oracle = batch.run(rule)?;
            let mean = Mean::for_rule(rule, width).ok_or(Error::Config)?;
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..=61 {
                for split in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    use crate::cuda::targets::mean::Pass;
                    batch.launch_mean(
                        mean,
                        true,
                        None,
                        None,
                        if split { Pass::Short } else { Pass::General },
                    );
                    fence::wait(
                        &batch.client,
                        [batch.policy.handle.clone(), batch.value.handle.clone()],
                    )?;
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    if round == 0 {
                        let (pol, v) = batch.download(true)?;
                        let pol = pol.ok_or(Error::Dimensions)?;
                        for (a, b) in pol
                            .as_slice()
                            .iter()
                            .chain(v.as_slice())
                            .zip(oracle.policy.iter().chain(&oracle.value))
                        {
                            assert!((a - b).abs() <= 2e-12);
                        }
                    } else {
                        times[usize::from(split)].push(elapsed);
                    }
                }
            }
            for (i, mut values) in times.into_iter().enumerate() {
                values.sort_unstable_by(f64::total_cmp);
                eprintln!(
                    "widths rows={rows} actions={width} rule={rule:?} split={i} med_us={:.3} p95_us={:.3}",
                    values[30], values[57]
                );
            }
        }
    }
    Ok(())
}
