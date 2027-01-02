//! Compare checked Rust targets to RLax. The Python driver reads the fixtures after timing.

use arbolearn::rl::{
    Step, Transition,
    returns::{Error, Trace, off_policy_returns},
};
use arbolearn_device::{TraceBatch, TraceColumns};
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

type Inputs = [f64; 6];
type Row = Transition<(), (), f64, Inputs>;

fn sample(i: usize) -> Inputs {
    let signed = |k| ((i * k % 127) as f64 - 63.) / 32.;
    [
        signed(17),
        if i.is_multiple_of(101) {
            0.
        } else {
            1. - (i % 5) as f64 / 64.
        },
        signed(23),
        signed(31),
        (i * 13 % 33) as f64 / 32.,
        (i * 7 % 32 + 1) as f64 / 32.,
    ]
}

fn estimate(row: &Row, retrace: bool) -> Trace {
    let [_, _, value, q, target, behavior] = row.info;
    if retrace {
        Trace::retrace(value, q, target, behavior)
    } else {
        Trace::tree_backup(value, q, target)
    }
}

fn run(rows: &[Row], steps: usize, retrace: bool) -> Result<Vec<Vec<f64>>, Error> {
    rows.chunks_exact(steps)
        .map(|window| off_policy_returns(window, 0.97, 0.85, |r| estimate(r, retrace), |_, _| 0.75))
        .collect()
}

fn measure_scan(
    mut scan: impl FnMut() -> Result<Vec<f64>, arbolearn_device::Error>,
    expected: &[Vec<f64>],
    repeat: usize,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut times = Vec::new();
    let lanes = expected.len();
    for _ in 0..=repeat {
        let start = Instant::now();
        let output = scan()?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        if output.len() != expected.iter().map(Vec::len).sum::<usize>() {
            return Err("missing targets".into());
        }
        for (i, &v) in output.iter().enumerate() {
            let value = expected
                .get(i % lanes)
                .and_then(|r| r.get(i / lanes))
                .ok_or("missing target")?;
            if !v.is_finite() || (v - value).abs() > 1e-12 {
                return Err("different packed target".into());
            }
        }
    }
    Ok(times)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let batch = args.next().ok_or("missing batch size")?.parse::<usize>()?;
    let steps = args
        .next()
        .ok_or("missing window length")?
        .parse::<usize>()?;
    let mut continuous = false;
    let mut repeat = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--continuous" if !continuous => continuous = true,
            "--repeat" if repeat.is_none() => {
                let n = args
                    .next()
                    .ok_or("missing repeat count")?
                    .parse::<std::num::NonZeroUsize>()?;
                repeat = Some(n.get());
            }
            _ => return Err("expected --continuous or --repeat COUNT after the dimensions".into()),
        }
    }
    let repeat = repeat.unwrap_or(11);
    let size = batch
        .checked_mul(steps)
        .filter(|&n| n > 0)
        .ok_or("invalid shape")?;
    let rows = (0..size)
        .map(|i| {
            let mut info = sample(i);
            if continuous {
                // Unit discount and unit target probability leave every internal trace live.
                info[1] = 1.;
                info[4] = 1.;
            }
            let mut next = Step::new((), info[0]);
            next.discount = info[1];
            Transition {
                observation: (),
                action: (),
                info,
                next,
            }
        })
        .collect::<Vec<Row>>();
    let by_time = (0..size)
        .map(|i| rows.get((i % batch) * steps + i / batch).copied())
        .collect::<Option<Vec<_>>>()
        .ok_or("wrong row order")?;
    // Prepare the same numerical columns as the Python driver, independently of the timed calls.
    let rewards: Vec<_> = by_time.iter().map(|r| r.next.reward).collect();
    let discounts: Vec<_> = by_time.iter().map(|r| r.next.discount).collect();
    let mut values: Vec<_> = by_time.iter().skip(batch).map(|r| r.info[2]).collect();
    values.resize(size, 0.75);
    let q: Vec<_> = by_time.iter().skip(batch).map(|r| r.info[3]).collect();
    let pi: Vec<_> = by_time.iter().skip(batch).map(|r| r.info[4]).collect();
    let mu: Vec<_> = by_time.iter().skip(batch).map(|r| r.info[5]).collect();
    let measure = |retrace| -> Result<_, Box<dyn std::error::Error>> {
        let targets = run(&rows, steps, retrace)?;
        let mut timings = vec![];
        for _ in 0..repeat {
            let start = Instant::now();
            let actual = run(black_box(&rows), steps, retrace)?;
            timings.push(start.elapsed().as_secs_f64() * 1000.);
            assert_eq!(actual, targets);
        }
        let prepare = || TraceBatch::new(&by_time, batch, |r| estimate(r, retrace), |_, _| 0.75);
        let end_to_end = measure_scan(|| prepare()?.run(0.97, 0.85), &targets, repeat)?;
        let columns = TraceColumns {
            lanes: batch,
            rewards: &rewards,
            discounts: &discounts,
            values: &values,
            q: &q,
            target: &pi,
            behavior: retrace.then_some(mu.as_slice()),
        };
        let direct = measure_scan(|| columns.run(0.97, 0.85), &targets, repeat)?;
        let frozen = measure_scan(|| columns.prepare()?.run(0.97, 0.85), &targets, repeat)?;
        let packed = prepare()?;
        let cpu = measure_scan(|| packed.run(0.97, 0.85), &targets, repeat)?;
        #[cfg(feature = "cuda")]
        let (gpu, complete) = {
            let mut cuda = packed.cuda(0);
            let gpu = measure_scan(|| cuda.run(0.97, 0.85), &targets, repeat)?;
            let complete =
                measure_scan(|| prepare()?.into_cuda(0).run(0.97, 0.85), &targets, repeat)?;
            (Some(gpu), Some(complete))
        };
        #[cfg(not(feature = "cuda"))]
        let (gpu, complete) = (None::<Vec<f64>>, None::<Vec<f64>>);
        Ok(json!({
            "targets":targets, "ms":timings, "packed":cpu, "prepare_cpu":end_to_end,
            "gpu":gpu, "prepare_gpu":complete, "direct":direct, "columns":frozen
        }))
    };
    let result = json!({
        "inputs": rows.iter().map(|r|r.info).collect::<Vec<_>>(),
        "tree": measure(false)?,
        "retrace": measure(true)?,
    });
    serde_json::to_writer(std::io::stdout().lock(), &result)?;
    Ok(())
}
