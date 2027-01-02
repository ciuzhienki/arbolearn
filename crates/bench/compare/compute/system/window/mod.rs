//! Fit changing inventory batches through the existing CPU decision plan.

use super::{
    Case, CpuRun, DecisionLoss, Index, MlpSchedule, MlpWeights, PERIOD, Problem, Result, Task,
    cache, checkpoint, digest, initial, ns,
};
use crate::dqn::Row;
use arbolearn::{
    rl::{Discrete, End, Step},
    rng::Rng,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, time::Instant};

mod index;
mod tests;

// Use the same state export, greedy readout, and clock as the repetition study.
include!("shared.rs");

const STEPS: usize = 384;
const BLOCK: usize = 32;
const SIZES: [usize; 4] = [4, 6, 8, 16];
const SPANS: [usize; 4] = [0, 8, 16, 32];
const CUTS: [usize; 3] = [31, 196, 289];
const CONTROL: [&str; 4] = ["four", "six", "eight", "sixteen"];
const TASKS: [&str; 4] = ["mix", "change", "six", "eight"];
const ARMS: [&str; 10] = [
    "cursor", "short", "medium", "full", "repeat", "static", "one", "union", "scan", "pair",
];
type Sample<'a> = Row<&'a [f32], ()>;

fn stream<'a>(data: &'a Problem, task: &str) -> Result<Vec<Vec<Sample<'a>>>> {
    let env = Task::Inventory.model()?;
    let seed = data.spec.seed;
    let mut rng = Rng::new(seed ^ 0x5281);
    let mut kinds = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
    Rng::new(seed ^ 0x5282).shuffle(&mut kinds);
    let mut sizes = SIZES.repeat(3);
    Rng::new(seed ^ 0x5283).shuffle(&mut sizes);
    let mut stock = env.start();
    let mut history = Vec::new();
    let mut arrive = |kind: usize, count: usize, rows: usize| -> Result<Vec<Sample<'a>>> {
        for _ in 0..count {
            let legal = env.legal(stock).ok_or("missing state")?;
            let explore = rng.next_u64().is_multiple_of(4);
            let order = if explore || kind < 2 {
                legal[rng.next_u64() as usize % legal.len()]
            } else {
                let goal: usize = if kind < 4 { 6 } else { 10 };
                goal.saturating_sub(stock).min(4)
            };
            let next = env.sample(stock, order, &mut rng)?;
            let left = next.observation.state;
            history.retain(|&(s, a, _, _)| (s, a) != (stock, order));
            history.push((stock, order, left, next.reward as f32));
            stock = left;
        }
        if history.len() < rows {
            return Err("insufficient distinct observations".into());
        }
        let view = |s: usize| Discrete::new(data.features[s].as_slice(), data.legal[s].clone());
        Ok(history
            .iter()
            .rev()
            .take(rows)
            .map(|&(s, a, left, reward)| Row {
                observation: view(s),
                action: a,
                next: Step {
                    observation: view(left),
                    end: End::Continuing,
                    reward: f64::from(reward),
                    discount: f64::from(data.spec.gamma as f32),
                },
                info: (),
            })
            .collect())
    };
    arrive(0, 256, 0)?;
    let mut batches = Vec::with_capacity(STEPS);
    for t in 0..STEPS {
        let block = t / BLOCK;
        let rows = match task {
            "mix" | "change" => sizes[block],
            _ => {
                SIZES[CONTROL
                    .iter()
                    .position(|&name| name == task)
                    .ok_or("unknown task")?]
            }
        };
        let offset = usize::from(task == "change" && t % BLOCK >= 2);
        let kind = kinds[(block + offset) % kinds.len()];
        batches.push(arrive(kind, if kind % 2 == 0 { 1 } else { 4 }, rows)?);
    }
    Ok(batches)
}

fn packed(data: &Problem, rows: &[Vec<Sample<'_>>]) -> Result<MlpSchedule> {
    let mut replay = MlpSchedule::new(data.input_width(), data.output_width(), data.config())?;
    for batch in rows {
        replay.push(&batch.iter().collect::<Vec<_>>())?;
    }
    Ok(replay)
}

fn timed(
    data: &Problem,
    rows: &[Vec<Sample<'_>>],
    model: &MlpWeights,
    arm: &str,
    selected: &[usize; 4],
) -> Result<(Value, Evidence)> {
    let start = Instant::now();
    let (out, packed_ns, ready, trained, exported, work) = {
        let replay = packed(data, rows)?;
        let plan = replay.decisions()?;
        let packed_ns = ns(start);
        let run = plan.start(model, DecisionLoss::Huber)?;
        let mut losses = Vec::with_capacity(8 * STEPS);
        let ready = ns(start);
        let (run, work) = index::train(run, arm, selected, &mut losses)?;
        let trained = ns(start);
        let out = save(&run, losses)?;
        let exported = ns(start);
        (out, packed_ns, ready, trained, exported, work)
    };
    let elapsed = ns(start);
    Ok((
        json!({
            "arm":arm, "packed":packed_ns, "ready":ready, "trained":trained,
            "exported":exported, "elapsed":elapsed, "work":work
        }),
        out,
    ))
}

#[derive(Deserialize)]
struct Panel {
    warmup: u64,
    seed: u64,
    trial: usize,
    // Empty during selection. Otherwise map each batch width to a fixed span.
    selected: Option<[usize; 4]>,
}

const FOUR: [usize; 4] = [0, 1, 3, 2];
const TEN: [usize; 10] = [0, 1, 9, 2, 8, 3, 7, 4, 6, 5];

fn trial(data: &Problem, panel: &Panel, slot: usize, number: usize) -> Result<Value> {
    let blind = panel.selected.is_some();
    let task = TASKS[slot];
    let order = if blind { &TEN[..] } else { &FOUR[..] };
    let shift = if blind {
        slot + number % 4 + number / 4
    } else {
        number
    };
    let selected = panel.selected.unwrap_or_default();
    let start = Instant::now();
    let rows = stream(data, task)?;
    let model = initial(data, 0)?;
    let common = ns(start);
    let mut results = Vec::with_capacity(order.len() + 1);
    let mut times = Vec::with_capacity(order.len() + 1);
    let methods = order.iter().map(|&i| ARMS[(i + shift) % order.len()]);
    for arm in methods.chain(blind.then_some("resume")) {
        let (timing, out) = timed(data, &rows, &model, arm, &selected)?;
        times.push(timing);
        results.push(out);
    }
    let start = Instant::now();
    let replay = checkpoint::replay_digest(&packed(data, &rows)?)?;
    let baseline = times
        .iter()
        .position(|t| t["arm"] == "cursor")
        .ok_or("no cursor")?;
    let cursor = &results[baseline];
    let readout = |e: &Evidence| -> Result<_> {
        Ok((actions(data, &e.models.0)?, actions(data, &e.models.1)?))
    };
    let agreed = readout(cursor)?;
    let state = digest(&cursor.state)?;
    let losses = digest(&cursor.losses)?;
    for (output, time) in results.iter().zip(&times) {
        let decisions = readout(output)?;
        if output != cursor || agreed != decisions {
            fs::write(
                "mismatch.json",
                serde_json::to_vec(&json!({
                    "seed":data.spec.seed,"workload":task,"arm":time["arm"],
                    "losses":[losses,digest(&output.losses)?],
                    "state":[state,digest(&output.state)?],
                    "greedy":[agreed,decisions],
                }))?,
            )?;
            return Err("training mismatch".into());
        }
    }
    let (greedy, target) = agreed;
    let check = ns(start);
    Ok(json!({
        "seed":data.spec.seed,"trial":number,"workload":task,"replay":replay,
        "common":common,"check":check,"timings":times,"state":state,"losses":losses,
        "greedy":greedy,"greedy_target":target
    }))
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
        // Request the smallest supported feature template. Its samples are unused.
        let data = Case {
            task: Task::Inventory,
            steps: 12,
            seed,
        }
        .data()?;
        let generation = ns(now);
        let slots = if request.selected.is_some() { 4 } else { 1 };
        for i in FOUR.into_iter().take(slots) {
            let mut row = trial(&data, &request, (i + number) % slots, number)?;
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
