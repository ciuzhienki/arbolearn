//! Keep the queued search warm across alternating timing blocks.
//! Reload the inputs only. Recompute every output and memory estimate.

use super::*;
use std::io::{BufRead, Write};

#[derive(serde::Deserialize)]
struct RecordInputs {
    width: usize,
    blocks: usize,
    math: String,
    weights: Vec<f32>,
    positions: Vec<super::super::History>,
    result: Shape,
}

#[derive(serde::Deserialize)]
struct Shape {
    budget: u32,
    batch: usize,
}

pub(super) fn replay(path: &str) -> Result<()> {
    let data: RecordInputs = serde_json::from_reader(input(path)?)?;
    let Shape { budget, batch } = data.result;
    if budget == 0 || batch == 0 || batch != data.positions.len() {
        return Err("invalid replay shape".into());
    }
    let cases = corpus(data.positions)?;
    let c = crate::config(data.width, data.blocks);
    let net = match data.math.as_str() {
        "winograd" => CudaResidual::from_weights_winograd(c, &data.weights, 0)?,
        "fma" => CudaResidual::from_weights(c, &data.weights, 0)?,
        _ => return Err("expected fma or winograd".into()),
    };
    measure(&net, &cases, budget, None)?;
    Ok(())
}

pub(super) fn serve(
    header: &serde_json::Value,
    actions: &[i64],
    run: impl FnMut() -> Result<Vec<i64>>,
) -> Result<()> {
    let mut output = std::io::stdout().lock();
    writeln!(output, "{header}")?;
    output.flush()?;
    respond(std::io::stdin().lock(), output, actions, run)
}

fn respond(
    input: impl BufRead,
    mut output: impl Write,
    actions: &[i64],
    mut run: impl FnMut() -> Result<Vec<i64>>,
) -> Result<()> {
    // A request includes a warmup. Verification and pipe I/O stay
    // outside the clock. EOF releases the GPU allocations.
    for line in input.lines() {
        let n = line?.parse::<usize>()?;
        if !(1..=10_000).contains(&n) {
            return Err("expected 1 to 10000 timed calls per block".into());
        }
        let mut times = Vec::with_capacity(n);
        for i in 0..=n {
            let now = Instant::now();
            let got = run()?;
            let ms = now.elapsed().as_secs_f64() * 1e3;
            if got != actions {
                return Err("recommendations changed during paired timing".into());
            }
            if i > 0 {
                times.push(ms);
            }
        }
        writeln!(output, "{}", json!(times))?;
        output.flush()?;
    }
    Ok(())
}

#[test]
fn paired_timing_checks_warmups_and_excludes_them_from_each_block() -> Result<()> {
    let mut output = Vec::new();
    let mut calls = 0;
    respond(&b"2\n1\n"[..], &mut output, &[3], || {
        calls += 1;
        Ok(vec![3])
    })?;
    assert_eq!(calls, 5);
    let sizes = output
        .as_slice()
        .lines()
        .map(|line| -> Result<_> { Ok(serde_json::from_str::<Vec<f64>>(&line?)?.len()) })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(sizes, [2, 1]);
    for n in ["0", "10001", "invalid"] {
        assert!(respond(n.as_bytes(), Vec::new(), &[3], || Ok(vec![3])).is_err());
    }
    let mut calls = 0;
    assert!(
        respond(&b"1\n"[..], Vec::new(), &[3], || {
            calls += 1;
            Ok(vec![4])
        })
        .is_err()
    );
    assert_eq!(calls, 1);
    Ok(())
}
