//! Paired requests. Every timed result is inspected after the clock stops.

use super::*;
use std::time::Instant;

fn check(result: HostColumn, reference: &[f64]) {
    assert_eq!(result.as_slice().len(), reference.len());
    if let Some(i) = result
        .as_slice()
        .iter()
        .zip(reference)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        panic!(
            "changed row {i}: {} vs {}",
            result.as_slice()[i],
            reference[i]
        );
    }
}

fn run<const P: bool>(c: &Case, gpu: &mut CudaTraceBatch, i: usize) -> Result<HostColumn, Error> {
    match i {
        0 => gpu.earlier::<P>(c.g, c.l),
        1 => gpu.evaluate::<P>(c.g, c.l),
        _ => Err(Error::Config),
    }
}

fn cold<const P: bool>(c: &Case) -> Result<(), Error> {
    let start = Instant::now();
    let mut gpu = c.upload();
    let output = run::<P>(c, &mut gpu, c.first)?;
    let time = start.elapsed().as_nanos();
    let plan = Some((c.g, c.l, c.layout::<P>().0, P));
    assert_eq!(gpu.predicted, plan);
    assert_eq!(gpu.planes, c.planes);
    assert!(!gpu.split);
    let again = Instant::now();
    let repeated = run::<P>(c, &mut gpu, c.first)?;
    let reuse = again.elapsed().as_nanos();
    assert_eq!(gpu.predicted, plan);
    let reference = gpu.sweep::<P>(c.g, c.l, 0)?;
    check(output, reference.as_slice());
    check(repeated, reference.as_slice());
    println!("cold\t{}\t{}\t{time}\t{reuse}", c.id, c.first);
    Ok(())
}

fn one<const P: bool>(
    c: &Case,
    gpu: &mut CudaTraceBatch,
    mode: &str,
    i: usize,
    reference: &[f64],
) -> Result<u128, Error> {
    let (width, _) = c.layout::<P>();
    if mode == "resident" {
        gpu.predicted = None;
    } else {
        assert_eq!(gpu.predicted, Some((c.g, c.l, width, P)));
    }
    let start = Instant::now();
    let output = if mode == "upload" {
        run::<P>(c, &mut c.upload(), i)?
    } else {
        run::<P>(c, gpu, i)?
    };
    let ns = start.elapsed().as_nanos();
    assert_eq!(gpu.predicted, Some((c.g, c.l, width, P)));
    check(output, reference);
    Ok(ns)
}

pub(super) fn compare<const P: bool>(c: &Case, rounds: usize) -> Result<(), Error> {
    if rounds == 0 {
        return cold::<P>(c);
    }
    let mut batch = [c.upload(), c.upload()];
    for gpu in &batch {
        assert!(!gpu.split);
        assert_eq!(gpu.planes, c.planes);
    }
    let serial = batch[0].sweep::<P>(c.g, c.l, 0)?.into_vec();
    let cpu = || {
        if P {
            c.host.run_compensated(c.g, c.l)
        } else {
            c.host.run(c.g, c.l)
        }
    };
    let target = cpu()?;
    assert_eq!(target.len(), serial.len());
    let mut gap = 0_f64;
    for (actual, expected) in serial.iter().zip(&target) {
        assert!(actual.is_finite() && expected.is_finite());
        gap = gap.max((actual - expected).abs());
    }
    assert!(gap < 1e-10);
    for (i, gpu) in batch.iter_mut().enumerate() {
        check(run::<P>(c, gpu, i)?, &serial);
    }
    // Measure work and all consumed high and low words outside the timers.
    work::report::<P>(c, &batch, &serial)?;
    let (width, _) = c.layout::<P>();
    let slots = c.steps.div_ceil(width) * c.lanes * if P { 2 } else { 1 };
    // Stale finite predictions could hide a missing write on the
    // repeated fixture. Also force a fresh pass from poisoned storage.
    for (i, gpu) in batch.iter_mut().enumerate() {
        gpu.guesses = Some(Buffer::owned(&gpu.client, vec![f64::NAN; slots]));
        gpu.predicted = None;
        check(run::<P>(c, gpu, i)?, &serial);
        check(run::<P>(c, gpu, i)?, &serial);
    }
    let mut controls = Vec::new();
    let mut samples = Vec::new();
    for r in 0..=rounds {
        if r < 4 {
            let start = Instant::now();
            let reference = batch[(c.first + r) % 2].sweep::<P>(c.g, c.l, 0)?;
            let elapsed = start.elapsed().as_nanos();
            check(reference, &serial);
            let start = Instant::now();
            let host = cpu()?;
            let cpu_ns = start.elapsed().as_nanos();
            assert_eq!(host, target);
            if r > 0 {
                controls.push((r, elapsed, cpu_ns));
            }
        }
        let mut modes = ["resident", "warm", "upload"];
        modes.rotate_left(r % 3);
        for (j, mode) in modes.into_iter().enumerate() {
            let first = (c.first + r + j) % 2;
            let mut ns = [0; 2];
            for i in [first, 1 - first] {
                ns[i] = one::<P>(c, &mut batch[i], mode, i, &serial)?;
            }
            if r > 0 {
                samples.push((r, j, mode, first, ns));
            }
        }
    }
    for (r, gpu, cpu) in controls {
        println!("serial\t{}\t{r}\t{gpu}\t{cpu}\t{gap}", c.id);
    }
    for (r, j, mode, first, [old, local]) in samples {
        println!("pair\t{}\t{r}\t{j}\t{mode}\t{first}\t{old}\t{local}", c.id);
    }
    Ok(())
}
