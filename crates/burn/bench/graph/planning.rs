//! Replay masked distributions and multiple value heads with shared and separate inputs.

use super::*;
use crate::{_cube::eager_cuda, Mlp, ResidualConfig, ResidualNet};

fn targets<M: Snapshot>(
    agent: &PolicyValue<M>,
    n: usize,
    step: usize,
    separate: bool,
    extra: Option<f32>,
) -> Result<PreparedBatch, Error> {
    let inputs = agent.network.inputs();
    let actions = agent.actions;
    let players = agent.network.outputs() - actions;
    let rows = if separate { 2 * n } else { n };
    let mut illegal = vec![false; n * actions];
    let mut probabilities = vec![0.; n * actions];
    for (i, (policy, mask)) in probabilities
        .chunks_exact_mut(actions)
        .zip(illegal.chunks_exact_mut(actions))
        .enumerate()
    {
        let selected = (i + step) % actions;
        *policy.get_mut(selected).ok_or(Error::Dimensions)? = 1.;
        *mask
            .get_mut((selected + 1) % actions)
            .ok_or(Error::Dimensions)? = true;
    }
    let labels: Vec<_> = (step..step + n * players)
        .map(|i| (i % 5) as f32 * 0.25 - 0.5)
        .collect();
    let encoded = Encoded {
        n,
        inputs,
        features: (step..step + rows * inputs)
            .map(|i| (i % 11) as f32 * 0.125 - 0.75)
            .collect(),
        illegal,
        probabilities,
        root_values: extra.map(|weight| RootValues {
            labels: labels.iter().rev().copied().collect(),
            weight,
        }),
        values: labels,
    };
    let mut data = Some(encoded);
    agent.prepare(n, |_, device| {
        Ok(data.take().ok_or(Error::Dimensions)?.tensors(device))
    })
}

fn residual(device: &Device) -> Result<ResidualNet, Error> {
    ResidualNet::new(
        ResidualConfig {
            image: [3, 3, 2],
            width: 4,
            blocks: 1,
            actions: 3,
            values: 2,
        },
        device,
        11,
    )
}

// The middle step has a finite label that overflows the squared loss.
fn reject_overflow<M: Snapshot>(
    actual: &mut PolicyValue<M>,
    run: &mut impl CudaUpdate<PolicyValue<M>>,
    a: &PreparedBatch,
    b: &PreparedBatch,
) -> Result<(), Error> {
    use crate::planning::{Position, Target};

    let features = vec![0.; actual.model().inputs()];
    let row = Target {
        position: Position {
            features: &features,
            legal: &[0, 1],
        },
        policy: &[1., 0., 0.],
        value: &[f64::from(f32::MAX), 0.],
    };
    let bad = actual.prepare_indexed(&[&row; 7], None)?;
    assert_eq!(
        run.fit(actual, &[(&bad, 0.001), (a, f64::MAX)]),
        Err(Error::InvalidRate)
    );
    assert_eq!(
        run.fit(actual, &[(a, 0.001), (&bad, 0.0005), (b, 0.002)]),
        Err(Error::NonFiniteLoss)
    );
    Ok(())
}

fn compare<M: Snapshot>(
    template: M,
    device: &Device,
    separate: bool,
    extra: Option<f32>,
    export: impl Fn(&M) -> Result<Vec<f32>, Error>,
) -> Result<(), Error> {
    let mut actual = PolicyValue::indexed(template.snapshot(device)?, 2, device, 0.002)?;
    let mut expected = PolicyValue::indexed(template, 2, device, 0.002)?;
    let a = targets(&actual, 7, 0, separate, extra)?;
    let b = targets(&actual, 7, 1, separate, extra)?;
    let short = targets(&actual, 6, 1, separate, extra)?;
    let mixed = targets(&actual, 7, 2, !separate, None)?;
    let mut run = actual.prepare_cuda_update(&a)?;
    let frozen = actual.network.clone();
    let before = export(&frozen)?;
    let check = |actual: &M, expected: &M| -> Result<(), Error> {
        let x = export(actual)?;
        let y = export(expected)?;
        assert_eq!(x.len(), y.len());
        for (v, w) in x.iter().zip(y) {
            assert!((*v - w).abs() < 2e-5, "weight {v} vs {w}");
        }
        Ok(())
    };
    assert_eq!(run.fit(&mut actual, &[]), Err(Error::EmptyBatch));
    for (i, data) in [&a, &b, &b, &a, &b, &a].into_iter().enumerate() {
        let rate = 0.002 / (i + 1) as f64;
        if i == 2 {
            let committed = export(actual.model())?;
            let mut incomplete = record(&actual, data)?;
            let mut fields = inputs(data.data.single().ok_or(Error::Dimensions)?)?;
            let last = fields.pop().ok_or(Error::Dimensions)?;
            for mismatch in [fields.clone(), {
                fields.extend([last.clone(), last]);
                fields
            }] {
                assert_eq!(
                    incomplete.gradient.update(
                        &mut actual.network,
                        &mut actual.optimizer,
                        rate,
                        mismatch
                    ),
                    Err(Error::Dimensions)
                );
            }
            for invalid in [&short, &mixed] {
                assert_eq!(
                    run.update(&mut actual, invalid, rate),
                    Err(Error::Dimensions)
                );
                assert_eq!(
                    run.fit(&mut actual, &[(data, rate), (invalid, rate)]),
                    Err(Error::Dimensions)
                );
            }
            assert!(run.update(&mut actual, &a, f64::NAN).is_err());
            if extra.is_some() {
                let changed = targets(&actual, 7, 0, separate, Some(0.125))?;
                assert_eq!(
                    run.update(&mut actual, &changed, rate),
                    Err(Error::Dimensions)
                );
                assert_eq!(
                    run.fit(&mut actual, &[(data, rate), (&changed, rate)]),
                    Err(Error::Dimensions)
                );
            }
            assert_eq!(export(actual.model())?, committed);
        }
        let loss = run.update(&mut actual, data, rate)?;
        let reference = expected.update_prepared_with_rate(data, rate)?;
        assert!(
            (loss - reference).abs() < 2e-5,
            "step {i} loss {loss} vs {reference}"
        );
        check(actual.model(), expected.model())?;
    }

    // Replace just the overflowing step on retry. The next single step checks the committed Adam moments.
    let c = targets(&actual, 7, 2, separate, extra)?;
    if !separate {
        let committed = export(actual.model())?;
        reject_overflow(&mut actual, &mut run, &c, &b)?;
        assert_eq!(export(actual.model())?, committed);
    }
    let steps = [(&c, 0.001), (&a, 0.0005), (&b, 0.002)];
    for n in [3, 1, 2, 3] {
        let group = steps.get(..n).ok_or(Error::Dimensions)?;
        let losses = run.fit(&mut actual, group)?;
        assert_eq!(losses.len(), n);
        for (loss, &(data, rate)) in losses.iter().zip(group) {
            let reference = expected.update_prepared_with_rate(data, rate)?;
            assert!(
                (*loss - reference).abs() < 2e-5,
                "loss {loss} vs {reference}"
            );
        }
        check(actual.model(), expected.model())?;
    }
    assert_eq!(export(&frozen)?, before);
    assert_ne!(export(actual.model())?, before);
    Ok(())
}

#[test]
fn masked_policy_and_value_replay_follows_the_same_adam_steps() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    for (separate, extra) in [(false, None), (true, None), (true, Some(0.375))] {
        compare(Mlp::new(18, 7, 5, &d, 5)?, &d, separate, extra, |m| {
            Ok(m.export()?.data.into_iter().map(|v| v as f32).collect())
        })?;
    }
    Ok(())
}

#[test]
fn spatial_policy_reuses_the_same_gradient_recording_implementation() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    compare(residual(&d)?, &d, true, Some(0.375), ResidualNet::export)
}

// Alternate the order. Both learners get independent Adam states and the same sequence of targets.
fn timing<M: Snapshot>(
    name: &str,
    template: M,
    device: &Device,
    n: usize,
    separate: bool,
    weights: impl Fn(&M) -> Result<Vec<f32>, Error>,
) -> Result<(), Error> {
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    const CALLS: usize = 64;
    let unix_ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .map_err(|_| Error::Output)
    };

    let make = || PolicyValue::indexed(template.snapshot(device)?, 2, device, 0.002);
    let sample = make()?;
    let batches = (0..7)
        .map(|i| targets(&sample, n, i, separate, None))
        .collect::<Result<Vec<_>, _>>()?;
    let start = Instant::now();
    let mut run = sample.prepare_cuda_update(batches.first().ok_or(Error::EmptyBatch)?)?;
    device
        .sync()
        .map_err(|_| Error::Cuda("waiting for graph setup"))?;
    let setup = start.elapsed().as_nanos();
    let mut warm = make()?;
    for i in 0..10 {
        let mut l = Vec::with_capacity(2);
        for graph in [i % 2 == 0, i % 2 != 0] {
            let mut agent = make()?;
            let mut step = |agent: &mut PolicyValue<M>, data: &PreparedBatch| {
                let loss = if graph {
                    run.update(agent, data, 0.002)?
                } else {
                    agent.update_prepared(data)?
                };
                device.sync().map_err(|_| Error::Cuda("waiting for Adam"))?;
                Ok::<_, Error>(loss)
            };
            let prime = Instant::now();
            for b in batches.iter().cycle() {
                step(&mut warm, b)?;
                if prime.elapsed().as_millis() >= 350 {
                    break;
                }
            }
            let mut times = Vec::with_capacity(CALLS);
            let mut losses = Vec::with_capacity(CALLS);
            let start_unix_ns = unix_ns()?;
            for b in batches.iter().cycle().take(CALLS) {
                let begin = Instant::now();
                let value = step(&mut agent, b)?;
                times.push(begin.elapsed().as_nanos());
                losses.push(value);
            }
            let end_unix_ns = unix_ns()?;
            let mut results = weights(&agent.network)?;
            results.append(&mut losses);
            l.push(results);
            let record = serde_json::json!({
                "model": name, "rows":n, "separate":separate, "round":i,
                "recorded":graph,"setup_ns":setup, "times_ns":times,
                "start_unix_ns": start_unix_ns, "end_unix_ns": end_unix_ns
            });
            println!("gradient_timing {record}");
        }
        let [x, y] = l.as_slice() else {
            return Err(Error::Output);
        };
        assert_eq!(x.len(), y.len());
        assert!(
            x.iter().zip(y).all(|(a, b)| (a - b).abs() < 2e-5),
            "step drift for {name}, iteration {i}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "Alternating CUDA timing blocks with fresh policy and value learners"]
fn measure_recorded_supervised_updates() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Err(Error::Dimensions);
    }
    for (rows, hidden, separate) in [(1, 7, false), (17, 31, true), (63, 95, false)] {
        timing(
            "mlp",
            Mlp::new(18, hidden, 5, &d, 5)?,
            &d,
            rows,
            separate,
            |m| Ok(m.export()?.data.into_iter().map(|v| v as f32).collect()),
        )?;
    }
    timing("residual", residual(&d)?, &d, 17, true, ResidualNet::export)
}

#[cfg(target_os = "linux")]
#[path = "lifetime.rs"]
mod lifetime;

#[cfg(all(feature = "profile-rolling", not(feature = "fusion")))]
#[path = "student/tests.rs"]
mod groups;

#[cfg(all(feature = "profile-rolling", not(feature = "fusion")))]
#[path = "student/timing.rs"]
mod fit_timing;
