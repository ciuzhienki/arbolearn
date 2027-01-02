//! Reuse recorded decisions and a fixed CUDA policy. Compare the lookup and scan with a scan that already has its advantage edges.

use super::{Error, Rng, Rule, VTraceSteps, close, reference};
use arbolearn_device::cuda::CudaRootBatch;
use std::time::Instant;

#[test]
#[ignore = "exclusive resident lookup and scan"]
fn resident_advantage_pairs() -> Result<(), Error> {
    // Compare inputs and outputs across processes outside the timed calls.
    let digest = |xs: &[f64]| {
        xs.iter()
            .fold(0u64, |s, x| s.rotate_left(7).wrapping_add(x.to_bits()))
    };
    let (gamma, lambda) = (0.97, 0.85);
    for (steps, lanes, count) in [
        (8, 1, 64),
        (257, 127, 4096),
        (2048, 8, 64),
        (256, 1024, 8192),
    ] {
        let mut rng = Rng::new(9742);
        let n = steps * lanes;
        let mut draw = |n| {
            (0..n)
                .map(|_| rng.next_u64() as i64 as f64 / i64::MAX as f64)
                .collect::<Vec<_>>()
        };
        let scores = draw(16 * count);
        let rewards = draw(n);
        let final_values = draw(n);
        let visits: Vec<_> = (0..scores.len())
            .map(|i| 1 + ((i * 7) % 17) as u32)
            .collect();
        let ids: Vec<_> = (0..n).map(|_| rng.index(count).unwrap() as u32).collect();
        let actions: Vec<_> = (0..n).map(|_| rng.index(16).unwrap() as u32).collect();
        let behavior: Vec<_> = (0..n).map(|i| (i % 37 + 1) as f64 / 74.).collect();
        let discounts: Vec<_> = (0..n)
            .map(|i| if i % 23 == 4 { 0. } else { 0.97 })
            .collect();
        let cuts: Vec<_> = (0..n).map(|i| i % 31 == 0).collect();
        let path = VTraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            actions: &actions,
            behavior: &behavior,
            roots: Some(&ids),
            cuts: Some(&cuts),
            bootstrap: Some(&final_values),
            bootstrap_roots: None,
        };
        let labels = CudaRootBatch::from_scores(16, &scores, Some(&visits), None, 0)?
            .prepare(Rule::Visits)?;
        let host = labels.read_decisions()?;
        let (_, expected) = reference(host.labels(), path, gamma, lambda);
        let tape = labels.record(path)?;
        // Keep the first lookup separate. Both readers return a host column.
        let start = Instant::now();
        let first = tape.read_advantages(&labels, gamma, lambda)?;
        let first_us = start.elapsed().as_secs_f64() * 1e6;
        close(first.as_slice(), &expected);
        let err = first
            .as_slice()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        let mut ready = tape.advantages(&labels, gamma)?;
        let mut samples = [Vec::new(), Vec::new()];
        for turn in 0..8 + 64 {
            for mode in [turn % 2, 1 - turn % 2] {
                let start = Instant::now();
                let got = if mode == 0 {
                    tape.read_advantages(&labels, gamma, lambda)?
                } else {
                    ready.read(1., lambda)?
                };
                let us = start.elapsed().as_secs_f64() * 1e6;
                assert_eq!(got.as_slice(), first.as_slice());
                if turn >= 8 {
                    samples[mode].push(us);
                }
            }
        }
        for (mode, mut t) in ["recorded", "ready"].into_iter().zip(samples) {
            t.sort_unstable_by(f64::total_cmp);
            let mid = t.len() / 2;
            let med = t[mid - 1].midpoint(t[mid]);
            let p95 = t[(t.len() * 95).div_ceil(100) - 1];
            println!(
                "resident,{steps},{lanes},{count},{mode},{med:.4},{p95:.4},{:.5},{:.3e},{},{:016x},{:016x},{:016x},{first_us:.2}",
                n as f64 / med,
                err,
                tape.payload_bytes(),
                digest(&host.labels().policy),
                digest(&host.labels().value),
                digest(first.as_slice())
            );
        }
    }
    Ok(())
}
