//! Two consecutive Othello searches with one frozen model per process.
use super::{CudaResidual, Fixed, Plan, config};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, time::Instant};

#[allow(
    dead_code,
    clippy::new_without_default,
    clippy::manual_isolate_lowest_one
)]
mod board;
mod tree;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    pair: String,
    route: String,
}

fn elapsed(start: Instant) -> Result<u64> {
    let ns = start.elapsed().as_nanos();
    if ns == 0 {
        return Err("zero interval".into());
    }
    Ok(ns.try_into()?)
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

struct Predictor<'a> {
    model: Option<&'a CudaResidual>,
    replay: Option<&'a [u8]>,
    limited: bool,
    graph: bool,
    slots: [Option<Fixed<'a>>; 2],
    calls: [usize; 2],
}

impl Predictor<'_> {
    fn predict(&mut self, x: &[f32], root: bool) -> Result<(&'static str, Vec<f32>)> {
        let rows = x.len() / 128;
        let max = if self.limited { 32 } else { 33 };
        let slot = usize::from(rows != 1);
        let mode = if self.graph && !root && (rows == 1 || rows == max) {
            self.calls[slot] += 1;
            match self.calls[slot] {
                1 => "eager",
                2 => "capture",
                _ => "replay",
            }
        } else {
            "direct"
        };
        let Some(model) = self.model else {
            if let Some(bytes) = &mut self.replay {
                let scores = bytes.split_off(..rows * 66 * 4).ok_or("short replay")?;
                let out = scores
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                return Ok((mode, out));
            }
            // CPU-only fixture. A board-dependent value makes packing mistakes observable.
            let mut out = Vec::with_capacity(rows * 66);
            for line in x.as_chunks::<128>().0 {
                let mut v = 0.;
                for pair in line.as_chunks::<2>().0 {
                    let diff = pair[0] - pair[1];
                    out.push(diff);
                    v += diff;
                }
                out.extend([0., v / 64.]);
            }
            return Ok((mode, out));
        };
        if mode == "direct" {
            return Ok((mode, model.predict(x)?));
        }
        if mode == "eager" {
            self.slots[slot] = Some(Fixed::new(model, rows)?);
        }
        let batch = self.slots[slot].as_mut().ok_or("empty slot")?;
        if batch.ready()?.plan.n != rows {
            return Err("wrong private plan".into());
        }
        if mode == "capture" {
            batch.capture()?;
        }
        Ok((mode, batch.predict(x, mode != "eager")?))
    }

    fn cache(&self) -> Result<Value> {
        let Some(model) = self.model else {
            return Ok(Value::Null);
        };
        let cache = model.cache.try_borrow()?;
        let plans = cache.plans.iter().map(descriptor).collect::<Vec<_>>();
        let storage = cache.storage.as_ref().ok_or("missing direct storage")?;
        let mut private = Vec::new();
        for batch in self.slots.iter().flatten() {
            let ready = batch.ready()?;
            private.push((descriptor(&ready.plan), ready.graph.is_some()));
        }
        Ok(json!({
            "plans":plans,"capacity":storage.buffers.capacity,"workspace":storage.workspace.len(),
            "private":private,
        }))
    }
}

fn weights(path: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(path)?;
    if raw.len() != 4 * config().parameters()? {
        return Err("wrong weight count".into());
    }
    let values = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("invalid model".into());
    }
    Ok(values)
}

impl CudaResidual {
    pub(crate) fn tailbatch() -> Result<()> {
        let args = std::env::args_os().skip(1).collect::<Vec<_>>();
        let (folder, fixture, replay) = match args.as_slice() {
            [folder] => (Path::new(folder), false, false),
            [flag, folder] if flag == "--fixture" => (Path::new(folder), true, false),
            [flag, folder] if flag == "--replay" => (Path::new(folder), false, true),
            _ => return Err("expected [--fixture|--replay] folder".into()),
        };
        let common = folder.parent().ok_or("missing input directory")?;
        let job: Job = serde_json::from_slice(&fs::read(folder.join("job.json"))?)?;
        let pair = match job.pair.as_str() {
            "AB" => [0, 1],
            "BA" => [1, 0],
            "CD" => [2, 3],
            "DC" => [3, 2],
            _ => return Err("bad pair".into()),
        };
        let (limited, graph) = match job.route.as_str() {
            "U" => (false, false),
            "D" => (true, false),
            "G" => (false, true),
            "S" => (true, true),
            _ => return Err("bad route".into()),
        };
        let roots = fs::read_to_string(common.join("roots.txt"))?
            .lines()
            .map(tree::root)
            .collect::<Result<Vec<_>>>()?;
        if roots.len() != tree::ROWS * 4 {
            return Err("incomplete roots".into());
        }
        let stream = replay
            .then(|| fs::read(folder.join("replay.f32")))
            .transpose()?;
        let weights = if fixture || replay {
            Vec::new()
        } else {
            weights(&common.join("final.f32"))?
        };
        let mut deliveries = Vec::with_capacity(2);
        let start = Instant::now();
        let model = if fixture || replay {
            None
        } else {
            Some(Self::from_weights_winograd(config(), &weights, 0)?)
        };
        let delivery = (|| -> Result<(u64, u64)> {
            let load = elapsed(start)?;
            let mut service = Predictor {
                model: model.as_ref(),
                replay: stream.as_deref(),
                limited,
                graph,
                slots: [None, None],
                calls: [0, 0],
            };
            for part in pair {
                let boards = &roots[part * tree::ROWS..(part + 1) * tree::ROWS];
                let now = Instant::now();
                let begin: u64 = now.duration_since(start).as_nanos().try_into()?;
                let reply = tree::serve(&mut service, boards, now)?;
                let end = elapsed(start)?;
                deliveries.push((begin, end, reply, service.cache()?));
            }
            if service.replay.is_some_and(|s| !s.is_empty()) {
                return Err("unused scores".into());
            }
            // Mark the start of closing before the private graphs leave scope.
            Ok((load, elapsed(start)?))
        })();
        // Try to drain even on an ordinary search error. Fixed guards also
        // protect interrupted transfers before private allocations drop.
        if let Some(net) = model {
            let closing = net.stream.synchronize();
            drop(net);
            if let Err(error) = closing {
                let message = format!("model close: {error:?}");
                if delivery.is_ok() {
                    return Err(message.into());
                }
                eprintln!("{message}");
            }
        }
        let (load, close) = delivery?;
        let wall = elapsed(start)?;
        let mut raw = Vec::new();
        let mut runs = Vec::new();
        for (begin, end, delivery, cache) in deliveries {
            runs.push(
                json!({"begin":begin,"end":end,"cache":cache,"result":delivery.record(&mut raw)?}),
            );
        }
        let result = json!({
            "fixture":fixture,"replay":replay,"pair":job.pair,"route":job.route,"load":load,
            "close":close,"wall":wall,"runs":runs,
        });
        fs::File::create_new(folder.join("scores.f32"))?.write_all(&raw)?;
        let mut writer =
            std::io::BufWriter::new(fs::File::create_new(folder.join("results.json"))?);
        serde_json::to_writer(&mut writer, &result)?;
        writer.flush()?;
        Ok(())
    }
}
