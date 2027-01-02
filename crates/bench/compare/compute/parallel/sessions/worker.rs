//! Private entry point for consecutive host calls. Outputs stay on the CPU.
use super::{CudaResidual, Fixed, Plan, config};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Scores = BTreeMap<usize, BTreeMap<u8, Vec<u32>>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    math: String,
    restart: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    order: Vec<usize>,
    requests: Vec<Vec<u8>>,
}

fn read(file: &Path, count: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(file)?;
    if bytes.len() != count * 4 {
        return Err("wrong file length".into());
    }
    let values: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    if !values.iter().all(|x| x.is_finite()) {
        return Err("nonfinite input".into());
    }
    Ok(values)
}

fn elapsed(start: Instant) -> Result<u64> {
    let n = start.elapsed().as_nanos();
    if n == 0 {
        return Err("invalid clock".into());
    }
    Ok(n.try_into()?)
}

fn descriptor(p: &Plan) -> [usize; 5] {
    [
        p.n,
        p.stem as usize,
        p.block as usize,
        p.bytes,
        4 * (p.in_len + p.len + p.inner_len.unwrap_or(0) + p.bias_len.unwrap_or(0) + p.out_len),
    ]
}

fn plans(model: &CudaResidual) -> Result<Vec<[usize; 5]>> {
    let cache = model.cache.borrow();
    let records: Vec<_> = cache.plans.iter().map(descriptor).collect();
    let alloc = cache.storage.as_ref().ok_or("no direct storage")?;
    if alloc.buffers.capacity != 32
        || Some(alloc.workspace.len()) != records.iter().map(|p| p[3]).max()
    {
        return Err("unexpected direct capacity".into());
    }
    Ok(records)
}

fn check(table: &mut Scores, ids: &[u8], data: &[f32]) -> Result<()> {
    if data.len() != ids.len() * 66 {
        return Err("wrong output length".into());
    }
    let rows = table.entry(ids.len()).or_default();
    for (&id, values) in ids.iter().zip(data.as_chunks::<66>().0) {
        let bits: Vec<_> = values.iter().map(|x| x.to_bits()).collect();
        if rows.entry(id).or_insert_with(|| bits.clone()) != &bits {
            return Err(format!("changed output for row {id} at shape {}", ids.len()).into());
        }
    }
    Ok(())
}

struct Delivery {
    values: Vec<f32>,
    times: Vec<u64>,
    wall: u64,
    allocations: usize,
    captures: usize,
    replays: usize,
}

// Each block starts without a private batch. A warm direct cache remains
// available on this model throughout. The first request per slot gets a
// useful eager prediction. Only a subsequent use records a graph.
fn serve(
    model: &CudaResidual,
    route: usize,
    inputs: &[Vec<f32>],
    reference: &[[usize; 5]],
) -> Result<Delivery> {
    let start = Instant::now();
    let mut values = Vec::with_capacity(inputs.iter().map(|x| x.len() / 128 * 66).sum());
    let mut times = Vec::with_capacity(inputs.len());
    let mut slots: [Option<Fixed<'_>>; 2] = [None, None];
    let mut allocations = 0;
    let mut captures = 0;
    let mut replays = 0;
    for input in inputs {
        let n = input.len() / 128;
        let output = if route == 0 {
            model.predict(input)?
        } else {
            let slot = &mut slots[usize::from(n == 32 && route != 3)];
            if let Some(batch) = slot
                && batch.ready()?.plan.n != n
            {
                drop(slot.take());
            }
            if slot.is_none() {
                let batch = Fixed::new(model, n)?;
                if !reference.contains(&descriptor(&batch.ready()?.plan)) {
                    return Err("fixed plan differs from direct".into());
                }
                *slot = Some(batch);
                allocations += 1;
            }
            let batch = slot.as_mut().ok_or("empty slot")?;
            let replay = route >= 2 && batch.ready()?.warm;
            if replay && batch.ready()?.graph.is_none() {
                batch.capture()?;
                captures += 1;
            }
            replays += usize::from(replay);
            batch.predict(input, replay)?
        };
        values.extend_from_slice(&output);
        drop(output);
        times.push(elapsed(start)?);
    }
    drop(slots);
    model.stream.synchronize().map_err(|_| "session close")?;
    let wall = elapsed(start)?;
    Ok(Delivery {
        values,
        times,
        wall,
        allocations,
        captures,
        replays,
    })
}

fn measure(
    model: &CudaResidual,
    case: &Case,
    panel: &[f32],
    table: &mut Scores,
    reference: &[[usize; 5]],
) -> Result<Value> {
    let mut inputs = Vec::new();
    for ids in &case.requests {
        if !matches!(ids.len(), 1 | 32) {
            return Err("unsupported shape".into());
        }
        let mut input = Vec::with_capacity(ids.len() * 128);
        for &id in ids {
            let i = usize::from(id) * 128;
            input.extend_from_slice(&panel[i..i + 128]);
        }
        inputs.push(input);
    }
    let mut runs = Vec::new();
    for &route in &case.order {
        if route > 3 {
            return Err("unknown route".into());
        }
        let block = serve(model, route, &inputs, reference)?;
        let mut i = 0;
        for ids in &case.requests {
            let end = i + ids.len() * 66;
            check(
                table,
                ids,
                block.values.get(i..end).ok_or("incomplete delivery")?,
            )?;
            i = end;
        }
        if i != block.values.len() || plans(model)? != reference {
            return Err("extra delivery or changed cache".into());
        }
        runs.push(json!({"route":route,"ends":block.times,"wall":block.wall,
            "allocations":block.allocations,"captures":block.captures,"replays":block.replays}));
    }
    Ok(json!({"name":case.name,"runs":runs}))
}

impl CudaResidual {
    pub(crate) fn sessions() -> Result<()> {
        let dir = std::env::args_os()
            .nth(1)
            .ok_or("missing input directory")?;
        let root = Path::new(&dir);
        let job: Job = serde_json::from_slice(&fs::read(root.join("job.json"))?)?;
        let files = root.parent().ok_or("missing common directory")?;
        let weights = read(&files.join("final.f32"), config().parameters()?)?;
        let panel = read(&files.join("features.f32"), 256 * 128)?;
        let load = match job.math.as_str() {
            "fma" => Self::from_weights,
            "winograd" => Self::from_weights_winograd,
            _ => return Err("unknown mode".into()),
        };
        let start = Instant::now();
        let model = load(config(), &weights, 0)?;
        let load_ns = elapsed(start)?;
        let mut table = Scores::new();
        let mut direct = Vec::new();
        for n in [1, 32] {
            let start = Instant::now();
            let values = model.predict(&panel[..n * 128])?;
            direct.push(elapsed(start)?);
            let ids: Vec<_> = (0..n as u8).collect();
            check(&mut table, &ids, &values)?;
        }
        let reference = plans(&model)?;
        let mut records = Vec::new();
        for case in &job.cases {
            records.push(measure(&model, case, &panel, &mut table, &reference)?);
        }
        let report = json!({"math":job.math,"restart":job.restart,"load":load_ns,
            "direct":direct,"plans":reference,"cases":records,"scores":table});
        let file = fs::File::create_new(root.join("results.json"))?;
        serde_json::to_writer(file, &report)?;
        Ok(())
    }
}
