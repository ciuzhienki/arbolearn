//! Validate and time the same Boltzmann output with alternative launches.
use super::*;
use crate::cuda::targets::{Mean, mean::Pass};

fn check(batch: &CudaRootBatch, expected: &[f64], values: &[f64]) -> Result<(), Error> {
    let (policy, value) = batch.download(true)?;
    let policy = policy.ok_or(Error::Dimensions)?;
    for (i, (a, b)) in policy
        .as_slice()
        .iter()
        .chain(value.as_slice())
        .zip(expected.iter().chain(values))
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "output {i} differs: {a:?}, {b:?}");
    }
    Ok(())
}

#[test]
fn tiled_matches_full_probabilities_and_exact_recovery() -> Result<(), Error> {
    for actions in [17, 24, 31, 32, 33, 64, 127, 256, 257, 511, 512, 513, 1024] {
        let n = actions * 39;
        let mut q: Vec<_> = (0..n)
            .map(|i| ((i * 137) % 997) as f64 / 327. - 1.5)
            .collect();
        let mut critic: Vec<_> = (0..n)
            .map(|i| ((i * 59) % 251) as f64 / 125. - 1.)
            .collect();
        let mut mask: Vec<_> = (0..n).map(|i| i % actions != 0 && i % 5 != 2).collect();
        for (i, ((row, y), flags)) in q
            .chunks_exact_mut(actions)
            .zip(critic.chunks_exact_mut(actions))
            .zip(mask.chunks_exact_mut(actions))
            .enumerate()
        {
            match i % 10 {
                0 => {
                    y.fill(-0.);
                    y[3] = 0.;
                }
                1 => {
                    row.fill(0.);
                    y.fill(0.);
                    y[1] = f64::MAX;
                    y[3] = -f64::MAX;
                    y[4] = 1.;
                    flags.fill(true);
                }
                2 => {
                    row.fill(-f64::MAX);
                    y.fill(f64::MAX);
                }
                3 => {
                    row.fill(0.);
                    row[1] = -186.;
                    y[1] = f64::MAX;
                    flags.fill(true);
                }
                4 => {
                    row.fill(-f64::MAX);
                    row[1] = f64::MAX;
                }
                5 => {
                    row.fill(0.);
                    y.fill(0.5);
                }
                6 => {
                    row.fill(0.);
                    y.fill(-0.5);
                }
                7 => {
                    flags.fill(false);
                    flags[actions - 1] = true;
                }
                8 => {
                    // The smallest positive mass can disappear on division.
                    row.fill(0.);
                    row[3] = -186.;
                    y.fill(-0.);
                    y[3] = 1.;
                    flags.fill(true);
                }
                _ => {
                    row.fill(-0.);
                    row[2] = 0.;
                    y.fill(-0.);
                    flags.fill(true);
                }
            }
            for ((a, b), &live) in row.iter_mut().zip(y).zip(flags.iter()) {
                if !live {
                    *a = f64::NAN;
                    *b = f64::INFINITY;
                }
            }
        }
        let mut batch = CudaRootBatch::from_owned_pair(actions, q, critic, None, Some(&mask), 0)?;
        // Make sure both runs allocate and initialize full outputs.
        let _ = batch.run(Rule::Argmax)?;
        for temperature in [f64::MIN_POSITIVE, 0.25, 0.37, 1., 2., f64::MAX] {
            let mean = Mean::Peak(temperature);
            batch.launch_mean(mean, true, None, None, Pass::General);
            let (policy, values) = batch.download(true)?;
            let policy = policy.ok_or(Error::Dimensions)?;
            if actions <= 512 {
                batch.launch_mean(mean, true, None, None, Pass::Tiled);
                check(&batch, policy.as_slice(), values.as_slice())?;
            }
            if actions >= 256 {
                batch.launch_mean(mean, true, None, None, Pass::Block);
                check(&batch, policy.as_slice(), values.as_slice())?;
            }
            if actions <= 32 {
                batch.launch_mean(mean, true, None, None, Pass::Short);
                check(&batch, policy.as_slice(), values.as_slice())?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "rotate short, tiled, block and general paired readouts on the same CUDA inputs"]
fn compare_boltzmann_layouts() -> Result<(), Error> {
    for (rows, width) in [
        (8192, 16),
        (4096, 24),
        (2048, 31),
        (4096, 64),
        (1024, 127),
        (4096, 256),
        (1024, 512),
        (17, 1024),
        (47, 513),
        (127, 257),
    ] {
        let mut batch = pair(rows, width)?;
        let rule = Rule::Boltzmann(0.25);
        let mean = Mean::for_rule(rule, width).ok_or(Error::Config)?;
        let expected = batch.run(rule)?;
        let mut modes = vec![(Pass::General, false, Vec::new())];
        for direct in [false, true] {
            if width <= 512 {
                modes.push((Pass::Tiled, direct, Vec::new()));
            }
            if width >= 256 {
                modes.push((Pass::Block, direct, Vec::new()));
            }
            if width <= 32 {
                modes.push((Pass::Short, direct, Vec::new()));
            }
        }
        for round in 0..102 {
            for (pass, direct, times) in &mut modes {
                let start = Instant::now();
                batch.reduce(mean, true, None, None, *pass, *direct);
                fence::wait(
                    &batch.client,
                    [batch.policy.handle.clone(), batch.value.handle.clone()],
                )?;
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                if round >= 6 {
                    times.push(elapsed);
                }
                if round == 0 {
                    check(&batch, &expected.policy, &expected.value)?;
                }
            }
            modes.rotate_left(1);
        }
        for (pass, direct, mut times) in modes {
            times.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "soft rows={rows} width={width} pass={pass:?} direct={direct} median_us={:.3} p95_us={:.3}",
                0.5 * (times[47] + times[48]),
                times[91]
            );
        }
    }
    Ok(())
}
