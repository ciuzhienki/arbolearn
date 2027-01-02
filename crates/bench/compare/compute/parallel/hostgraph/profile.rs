//! A schedule is provided externally. No RNG or models are trained here.
use super::*;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

type Check<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    math: String,
    rows: usize,
    weights: PathBuf,
    features: PathBuf,
    calls: Vec<[usize; 2]>,
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];

fn read(path: &Path) -> Check<Vec<f32>> {
    let bytes = fs::read(path)?;
    let (floats, tail) = bytes.as_chunks::<4>();
    if floats.is_empty() || !tail.is_empty() {
        return Err("invalid f32 file".into());
    }
    let data: Vec<_> = floats.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if data.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite data".into());
    }
    Ok(data)
}

fn time<T>(f: impl FnOnce() -> Result<T, Error>) -> Check<(u64, T)> {
    let start = Instant::now();
    let output = f()?;
    let ns = u64::try_from(start.elapsed().as_nanos())?;
    if ns == 0 {
        return Err("invalid clock".into());
    }
    Ok((ns, output))
}

fn bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|v| v.to_bits()).collect()
}

fn verify(reference: &[u32], scores: &[f32]) -> Check<()> {
    if reference.len() != scores.len() {
        return Err("score shape mismatch".into());
    }
    for (index, (&a, &b)) in reference.iter().zip(scores).enumerate() {
        if a != b.to_bits() || !b.is_finite() {
            return Err(format!("changed score {index}, {a} vs {}", b.to_bits()).into());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive CUDA access and an externally committed schedule"]
fn matched_host_predictions() -> Check<()> {
    let folder = PathBuf::from(std::env::var_os("HOSTGRAPH_DIR").ok_or("missing HOSTGRAPH_DIR")?);
    let job: Job = serde_json::from_slice(&fs::read(folder.join("job.json"))?)?;
    let c = config();
    let n = job.rows;
    let load = match job.math.as_str() {
        "fma" => CudaResidual::from_weights,
        "winograd" => CudaResidual::from_weights_winograd,
        _ => return Err("unknown math".into()),
    };
    let weights = read(&folder.join(&job.weights))?;
    let features = read(&folder.join(&job.features))?;
    let rows = features.len() / 128;
    if weights.len() != c.parameters()?
        || !features.len().is_multiple_of(128)
        || n == 0
        || n > rows
        || job.calls.is_empty()
        || job
            .calls
            .iter()
            .any(|&[start, order]| start > rows - n || order >= ORDERS.len())
    {
        return Err("invalid model, feature panel or schedule".into());
    }
    let inputs = |start| {
        features
            .get(start * 128..(start + n) * 128)
            .ok_or("invalid range")
    };
    let warm = inputs(0)?;
    let (load_ns, model) = time(|| load(c, &weights, 0))?;
    let (first_ns, direct) = time(|| model.predict(warm))?;
    let (reserve_ns, mut fixed) = time(|| Fixed::new(&model, n))?;
    let (warm_ns, eager) = time(|| fixed.predict(warm, false))?;
    let (capture_ns, ()) = time(|| fixed.capture())?;
    let (replay_ns, graph) = time(|| fixed.predict(warm, true))?;
    let expected = bits(&direct);
    if expected.len() != 66 * n {
        return Err("wrong output shape".into());
    }
    verify(&expected, &eager)?;
    verify(&expected, &graph)?;
    let plan = |p: &Plan| (p.stem as i32, p.block as i32, p.bytes);
    let selected = plan(&fixed.ready()?.plan);
    if model
        .cache
        .borrow()
        .plans
        .iter()
        .find(|p| p.n == n)
        .map(plan)
        != Some(selected)
    {
        return Err("different convolution plans".into());
    }
    let mut table = BTreeMap::from([(0, expected)]);
    let mut trials = Vec::with_capacity(job.calls.len());
    for [base, ordering] in job.calls {
        let data = inputs(base)?;
        let mut ns = [0; 3];
        let mut scores: [Vec<f32>; 3] = Default::default();
        for &route in ORDERS.get(ordering).ok_or("invalid order")? {
            let (elapsed, out) = time(|| match route {
                0 => model.predict(data),
                1 => fixed.predict(data, false),
                _ => fixed.predict(data, true),
            })?;
            *ns.get_mut(route).ok_or("invalid clock slot")? = elapsed;
            *scores.get_mut(route).ok_or("invalid score slot")? = out;
        }
        let expected = table.entry(base).or_insert_with(|| bits(&scores[0]));
        if expected.len() != 66 * n {
            return Err("incomplete batch".into());
        }
        for out in &scores {
            verify(expected, out)?;
        }
        trials.push((base, ordering, ns));
    }
    let receipt = json!({
        "math": job.math, "rows": n, "panel_rows": rows, "plan": selected,
        "setup_ns": {"load": load_ns, "direct": first_ns, "reserve": reserve_ns,
                     "eager": warm_ns, "capture": capture_ns, "graph": replay_ns},
        "routes": ["direct", "fixed", "graph"], "orders": ORDERS, "trials": trials,
        "scores": table,
    });
    let mut output = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(folder.join("results.json"))?;
    serde_json::to_writer(&mut output, &receipt)?;
    writeln!(output)?;
    output.sync_all()?;
    Ok(())
}
