//! Exercise CPU projection reuse with a changing replay.

use super::{
    Case, CpuRun, DecisionLoss, DecisionPlan, Index, MlpSchedule, MlpWeights, PERIOD, Problem,
    Result, Task, cache, checkpoint, digest, initial, ns,
};
use crate::dqn::Row;
use arbolearn::rng::Rng;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, time::Instant};

mod reuse;
mod tests;

// Row filters, state export, action scoring, and clock from the repetition study.
include!("shared.rs");

const STEPS: usize = 384;
const BATCHES: [usize; 4] = [10, 11, 22, 44];
const CASES: [&str; 6] = ["focus", "small", "late", "switch", "unique", "burst"];
const ARMS: [&str; 6] = ["cursor", "repeat", "block", "short", "prefix", "guard"];
const CUTS: [usize; 3] = [31, 196, 289];

fn focus<'a>(data: &Problem, rows: &'a [Sample<'a>]) -> Result<Vec<&'a Sample<'a>>> {
    let mut selected = Vec::with_capacity(data.spec.steps * 22);
    for (step, sweep) in rows.as_chunks::<44>().0.iter().enumerate() {
        let index = data.spec.seed as usize + step / 8;
        let allowed: Vec<_> = data
            .live
            .iter()
            .copied()
            .cycle()
            .skip(index % 11)
            .take(6 + index % 6)
            .collect();
        for row in sweep {
            let state = row
                .observation
                .state
                .iter()
                .position(|&x| x == 1.)
                .ok_or("state")?;
            if allowed.contains(&state) {
                selected.push(row);
                if selected.len() == (step + 1) * 22 {
                    break;
                }
            }
        }
        if selected.len() != (step + 1) * 22 {
            return Err("short focused batch".into());
        }
    }
    Ok(selected)
}

fn packed(data: &Problem, rows: &[&Sample<'_>], workload: &str) -> Result<MlpSchedule> {
    let batch = match workload {
        "small" => 10,
        "unique" => 11,
        _ => 22,
    };
    let mut replay = schedule(data, rows, batch)?;
    match workload {
        "focus" | "small" | "unique" => return Ok(replay),
        "late" | "switch" | "burst" => (),
        _ => return Err("unknown workload".into()),
    }
    let mut kinds = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let mut cuts = [0; 12];
    if workload == "switch" {
        let mut rng = Rng::new(data.spec.seed ^ 0xadd5);
        rng.shuffle(&mut kinds);
        cuts = kinds.map(|_| 1 + (rng.next_u64() % 31) as usize);
    }
    for (t, batch) in replay.batches.iter_mut().enumerate() {
        let block = t / 32;
        if workload == "late" && t % 32 == 31 {
            let mut seen = [false; 16];
            for x in batch.actions.current.as_chunks_mut::<16>().0 {
                let s = x.iter().position(|&v| v == 1.).ok_or("state")?;
                if seen[s] {
                    x[15] = 0.5;
                }
                seen[s] = true;
            }
            let next = &mut batch
                .successors
                .as_mut()
                .ok_or("no live successor")?
                .roots
                .next;
            *next.last_mut().ok_or("empty next")? = 0.75;
        }
        if workload == "burst"
            || workload == "switch"
                && matches!((kinds[block], t % 32 < cuts[block]), (1, false) | (2, true))
        {
            let next = batch
                .successors
                .as_mut()
                .map_or(&mut [][..], |s| s.roots.next.as_mut_slice());
            let inputs = batch
                .actions
                .current
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .chain(next.as_chunks_mut::<16>().0);
            for (i, x) in inputs.enumerate() {
                x[15] = if workload == "burst" {
                    (512 + t) as f32 / 1024.
                } else {
                    (32768 + 44 * t + i) as f32 / 65536.
                };
            }
        }
    }
    Ok(replay)
}

fn timed(
    data: &Problem,
    rows: &[&Sample<'_>],
    weights: &MlpWeights,
    workload: &str,
    arm: &str,
    cuts: &[usize],
) -> Result<(Value, Evidence)> {
    let start = Instant::now();
    let (evidence, packed_ns, ready, trained, exported, work) = {
        let replay = packed(data, rows, workload)?;
        let plan = replay.decisions()?;
        let packed_ns = ns(start);
        let run = plan.start(weights, DecisionLoss::Huber)?;
        let mut losses = Vec::with_capacity(8 * data.spec.steps);
        let ready = ns(start);
        let (run, work) = reuse::train(run, arm, cuts, &mut losses)?;
        let trained = ns(start);
        let evidence = save(&run, losses)?;
        let exported = ns(start);
        (evidence, packed_ns, ready, trained, exported, work)
    };
    let elapsed = ns(start);
    Ok((
        json!({
            "arm":arm, "packed":packed_ns, "ready":ready, "trained":trained, "exported":exported,
            "elapsed":elapsed, "work":work
        }),
        evidence,
    ))
}

fn trial(data: &Problem, slot: usize, number: usize, shift: usize) -> Result<Value> {
    let task = CASES[slot];
    let start = Instant::now();
    let rows = data.rows()?;
    let selected = match task {
        "small" => subset(data, &rows, 10)?,
        "unique" => subset(data, &rows, 11)?,
        "late" | "burst" => subset(data, &rows, 22)?,
        _ => focus(data, &rows)?,
    };
    let model = initial(data, 0)?;
    let common = ns(start);
    let mut timings = Vec::with_capacity(7);
    let mut results = Vec::with_capacity(7);
    for i in [0, 1, 5, 2, 4, 3] {
        let method = ARMS[(i + shift + slot) % 6];
        let (timing, out) = timed(data, &selected, &model, task, method, &[])?;
        timings.push(timing);
        results.push(out);
    }
    let (mut recovery, resumed) = timed(data, &selected, &model, task, "guard", &CUTS)?;
    recovery["arm"] = json!("resume");
    timings.push(recovery);
    results.push(resumed);
    let start = Instant::now();
    for (result, timing) in results.iter().zip(timings.iter_mut()) {
        timing["state"] = json!(digest(&result.state)?);
        timing["losses"] = json!(digest(&result.losses)?);
        timing["greedy"] = json!(actions(data, &result.models.0)?);
        timing["greedy_target"] = json!(actions(data, &result.models.1)?);
    }
    if !results.iter().all(|result| result == &results[0])
        || !timings.iter().all(|t| {
            t["greedy"] == timings[0]["greedy"] && t["greedy_target"] == timings[0]["greedy_target"]
        })
    {
        fs::write(
            "mismatch.json",
            serde_json::to_vec(&json!({
                "trial":number, "workload":task, "seed":data.spec.seed, "timings":timings
            }))?,
        )?;
        return Err("loss, training state or decision mismatch".into());
    }
    let replay = packed(data, &selected, task)?;
    let replay_id = checkpoint::replay_digest(&replay)?;
    let check = ns(start);
    Ok(json!({
        "seed":data.spec.seed, "trial":number, "workload":task,
        "common":common,"check":check,"replay":replay_id,"timings":timings
    }))
}

#[derive(Deserialize)]
struct Panel {
    warmup: u64,
    seed: u64,
    trial: usize,
    blind: bool,
}

#[test]
#[ignore = "a registered panel on one pinned CPU"]
fn panel() -> Result<()> {
    let request: Panel = serde_json::from_slice(&fs::read("panel.json")?)?;
    let mut file = fs::File::create_new("rows.jsonl")?;
    let (tick, median) = clock()?;
    for (warm, seed, number) in [
        (true, request.warmup, 0),
        (false, request.seed, request.trial),
    ] {
        let now = Instant::now();
        let data = Case {
            task: Task::Lake,
            steps: STEPS,
            seed,
        }
        .data()?;
        let generation = ns(now);
        let shift = if request.blind {
            number + number / 6
        } else {
            number
        };
        for i in [0, 1, 5, 2, 4, 3] {
            let mut row = trial(&data, (i + number) % 6, number, shift)?;
            if !warm {
                row["process"] = json!({
                    "pid":std::process::id(), "warmup":request.warmup,
                    "tick_ns":tick, "median_tick_ns":median, "generation":generation
                });
                serde_json::to_writer(&mut file, &row)?;
                writeln!(file)?;
            }
        }
    }
    file.sync_all()?;
    Ok(())
}
