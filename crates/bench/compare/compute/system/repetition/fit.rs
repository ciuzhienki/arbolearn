//! Compare the original cursor, dense index with fresh targets, and the full cache.

use super::{
    Case, CpuRun, DecisionLoss, Index, MlpSchedule, MlpWeights, PERIOD, Problem, Result, Task,
    cache, checkpoint, digest, initial, ns,
};
use crate::dqn::Row;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, time::Instant};

const STEPS: usize = 384;
const BATCHES: [usize; 4] = [10, 11, 22, 44];
const ARMS: [&str; 4] = ["cursor", "cache", "fresh", "repeat"];

fn order(shift: usize) -> [usize; 4] {
    [0, 1, 3, 2].map(|j| (j + shift) % 4)
}

type Sample<'a> = Row<&'a [f32], ()>;

// Keep the original shuffled order. Branch outcomes and action menus stay attached to each row.
fn subset<'a>(data: &Problem, rows: &'a [Sample<'a>], batch: usize) -> Result<Vec<&'a Sample<'a>>> {
    if !BATCHES.contains(&batch)
        || data.live.len() != 11
        || data.spec.batch != 44
        || rows.len() != 44 * data.spec.steps
    {
        return Err("unexpected Lake schedule".into());
    }
    let mut selected = Vec::with_capacity(batch * data.spec.steps);
    for (step, sweep) in rows.chunks_exact(44).enumerate() {
        let mut seen = [0; 16];
        for row in sweep {
            let s = row
                .observation
                .state
                .iter()
                .position(|&x| x == 1.)
                .ok_or("state tag")?;
            let features = row.observation.state;
            if features.len() != 16
                || features != data.features[s]
                || features
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| i != s && !(-0.125..=0.125).contains(&v))
            {
                return Err("invalid dense Lake input".into());
            }
            seen[s] += 1;
            if seen[s] <= (batch / 11).max(1) && (batch != 10 || s != data.live[step % 11]) {
                selected.push(row);
            }
        }
        if selected.len() != (step + 1) * batch || data.live.iter().any(|&s| seen[s] != 4) {
            return Err("unbalanced Lake batch".into());
        }
    }
    Ok(selected)
}

fn schedule(data: &Problem, selected: &[&Sample<'_>], batch: usize) -> Result<MlpSchedule> {
    let mut replay = MlpSchedule::new(data.input_width(), data.output_width(), data.config())?;
    for group in selected.chunks_exact(batch) {
        replay.push(group)?;
    }
    Ok(replay)
}

#[derive(PartialEq)]
struct Evidence {
    losses: Vec<u8>,
    state: Vec<u8>,
    models: (MlpWeights, MlpWeights),
}

fn save(run: &CpuRun<'_>, losses: Vec<u8>) -> Result<Evidence> {
    let adam = &run.state.online;
    if adam.updates != run.completed() || adam.second.iter().any(|x| *x < 0.) {
        return Err("invalid optimizer".into());
    }
    let mut state = Vec::with_capacity(16 + 16 * adam.weights.len());
    state.extend_from_slice(&(adam.updates as u64).to_le_bytes());
    state.extend_from_slice(&(run.completed() as u64).to_le_bytes());
    for v in [&adam.weights, &adam.first, &adam.second, &run.state.target] {
        for &x in v {
            if !x.is_finite() {
                return Err("non-finite optimizer or model".into());
            }
            state.extend_from_slice(&x.to_le_bytes());
        }
    }
    let models = run.models()?;
    for model in [&models.0, &models.1] {
        for v in &model.data {
            if !v.is_finite() {
                return Err("non-finite export".into());
            }
            state.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(Evidence {
        losses,
        state,
        models,
    })
}

fn timed(
    data: &Problem,
    selected: &[&Sample<'_>],
    weights: &MlpWeights,
    batch: usize,
    arm: &str,
) -> Result<(Value, Evidence)> {
    let indexed = matches!(arm, "cache" | "fresh");
    let start = Instant::now();
    let (evidence, built, prepared, advanced, exported, refreshes, size) = {
        let replay = schedule(data, selected, batch)?;
        let plan = replay.decisions()?;
        let built = ns(start);
        let index = indexed.then(|| Index::new(&plan)).flatten();
        let mut run = plan.start(weights, DecisionLoss::Huber)?;
        let mut cache = index.as_ref().map(|table| table.attach(&run));
        let size = index
            .as_ref()
            .map_or((0, 0), |table| table.size(run.state.shape));
        let mut losses = Vec::with_capacity(8 * data.spec.steps);
        let prepared = ns(start);
        while run.completed() < data.spec.steps {
            let loss = match arm {
                "fresh" => cache::fresh(&mut run, &mut cache)?,
                "cache" => cache::step(&mut run, &mut cache)?,
                "cursor" | "repeat" => run.advance()?,
                _ => return Err("unknown fit path".into()),
            }
            .ok_or("short replay")?;
            if !loss.huber.is_finite() || loss.huber.to_bits() != loss.objective.to_bits() {
                return Err("unexpected Huber loss".into());
            }
            losses.extend_from_slice(&loss.huber.to_le_bytes());
            losses.extend_from_slice(&loss.objective.to_le_bytes());
            if run.completed().is_multiple_of(PERIOD) {
                run.sync();
            }
        }
        let advanced = ns(start);
        let evidence = save(&run, losses)?;
        let exported = ns(start);
        let refreshes = cache.as_ref().map_or(0, |cache| cache.refreshes);
        (
            evidence, built, prepared, advanced, exported, refreshes, size,
        )
    };
    let elapsed = ns(start);
    Ok((
        json!({
            "arm":arm, "built":built, "prepared":prepared, "advanced":advanced, "exported":exported,
            "elapsed":elapsed, "refreshes":refreshes, "catalog":size.0, "payload":size.1,
            "fallback":indexed && size.0 == 0
        }),
        evidence,
    ))
}

fn actions(data: &Problem, model: &MlpWeights) -> Result<Vec<usize>> {
    let shape = super::Shape {
        input: model.inputs,
        width: model.hidden,
        output: model.outputs,
    };
    let packed = shape.pack(model);
    let mut hidden = vec![0.; shape.width];
    let mut choices = Vec::new();
    for &s in &data.live {
        shape.hidden(&packed, &data.features[s], &mut hidden);
        let mut best = None;
        for &a in &data.legal[s] {
            let value = shape.value(&packed, &hidden, a);
            if !value.is_finite() {
                return Err("non-finite score".into());
            }
            if best.is_none_or(|(q, _)| value > q) {
                best = Some((value, a));
            }
        }
        choices.push(best.ok_or("empty menu")?.1);
    }
    Ok(choices)
}

// Check the first over-capacity lookup outside the timer in Index::new traversal order.
fn abandon_at(replay: &MlpSchedule, limit: usize) -> usize {
    let mut seen = std::collections::HashSet::new();
    let mut probes = 0;
    for batch in &replay.batches {
        let next = batch
            .successors
            .as_ref()
            .map_or(&[][..], |live| &live.roots.next);
        for input in batch
            .actions
            .current
            .chunks_exact(replay.inputs)
            .chain(next.chunks_exact(replay.inputs))
        {
            probes += 1;
            seen.insert(input.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            if seen.len() > limit {
                return probes;
            }
        }
    }
    0
}

fn trial(
    data: &Problem,
    batch: usize,
    number: usize,
    slot: usize,
    generation: u64,
) -> Result<Value> {
    let now = Instant::now();
    let rows = data.rows()?;
    let selected = subset(data, &rows, batch)?;
    let weights = initial(data, 0)?;
    let common = ns(now);
    let mut timings = Vec::with_capacity(4);
    let mut results = Vec::with_capacity(4);
    for i in order(number + number / 4 + slot) {
        let (timing, result) = timed(data, &selected, &weights, batch, ARMS[i])?;
        timings.push(timing);
        results.push(result);
    }
    let start = Instant::now();
    for (result, timing) in results.iter().zip(timings.iter_mut()) {
        timing["state"] = json!(digest(&result.state)?);
        timing["losses"] = json!(digest(&result.losses)?);
        timing["greedy"] = json!(actions(data, &result.models.0)?);
    }
    if !results.iter().all(|result| result == &results[0])
        || !timings
            .iter()
            .all(|row| row["greedy"] == timings[0]["greedy"])
    {
        fs::write(
            "mismatch.json",
            serde_json::to_vec(&json!({
                "trial":number, "batch":batch, "seed":data.spec.seed, "timings":timings
            }))?,
        )?;
        return Err("loss or final state bytes changed".into());
    }
    let replay = schedule(data, &selected, batch)?;
    let successors: usize = replay
        .batches
        .iter()
        .filter_map(|b| b.successors.as_ref())
        .map(|s| s.roots.next.len() / replay.inputs)
        .sum();
    let input = checkpoint::replay_digest(&replay)?;
    let abandon = if batch == 10 {
        abandon_at(&replay, batch)
    } else {
        0
    };
    let check = ns(start);
    Ok(json!({
        "seed":data.spec.seed, "trial":number, "batch":batch, "steps":data.spec.steps,
        "common":common,"check":check,"live":successors,"replay":input,
        "generation":generation, "timings":timings, "abandon_at":abandon
    }))
}

#[derive(Deserialize)]
struct Panel {
    warmup: u64,
    seed: u64,
    trial: usize,
}

fn clock() -> Result<(u64, u64)> {
    let mut samples = Vec::with_capacity(10_000);
    let mut last = Instant::now();
    for _ in 0..10_000 {
        let now = Instant::now();
        if let Some(delta) = now.checked_duration_since(last) {
            if !delta.is_zero() {
                samples.push(delta.as_nanos() as u64);
            }
        } else {
            return Err("clock moved backward".into());
        }
        last = now;
    }
    samples.sort_unstable();
    Ok((
        *samples.first().ok_or("stalled clock")?,
        samples[samples.len() / 2],
    ))
}

#[test]
#[ignore = "a registered run on one pinned CPU"]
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
        for slot in order(number) {
            let mut row = trial(&data, BATCHES[slot], number, slot, generation)?;
            if !warm {
                row["process"] = json!({
                    "pid":std::process::id(), "warmup":request.warmup,
                    "tick_ns":tick, "median_tick_ns":median
                });
                serde_json::to_writer(&mut file, &row)?;
                writeln!(file)?;
            }
        }
    }
    file.sync_all()?;
    Ok(())
}

#[test]
fn nested_subsets_and_exports_match_the_sampler() -> Result<()> {
    let data = Case {
        task: Task::Lake,
        steps: 36,
        seed: 3157,
    }
    .data()?;
    let (tick, median) = clock()?;
    assert!(tick > 0 && tick <= median);
    let expected = [
        (
            277,
            "b9ae0b35a0e47e109f4b29000d4334f429a7bcca0ca134cc581cf4f425baf098",
            25,
        ),
        (
            307,
            "f496564845f8342da148c768aaaeda106a2c0f9fbb3fb3ce2fd0fd55938291c8",
            0,
        ),
        (
            618,
            "a55c15a8658b575f5d6c712fbfbcc9ffafa2076bf5ed5297aafc209dc678daa8",
            0,
        ),
        (
            1239,
            "50621cfe4e69fb59820633a76eae705f1897c7d963f7bb309acb01d75549e193",
            0,
        ),
    ];
    for (slot, (live, identity, abandon)) in expected.into_iter().enumerate() {
        let row = trial(&data, BATCHES[slot], 0, slot, 1)?;
        assert_eq!(row["live"], live);
        assert_eq!(row["replay"], identity);
        assert_eq!(row["abandon_at"], abandon);
        for fit in row["timings"].as_array().ok_or("fit array")? {
            assert_eq!(fit["greedy"].as_array().ok_or("policy array")?.len(), 11);
        }
    }
    Ok(())
}

#[test]
fn current_rows_and_successors_match_through_target_changes() -> Result<()> {
    let data = Case {
        task: Task::Lake,
        steps: 36,
        seed: 3157,
    }
    .data()?;
    let rows = data.rows()?;
    let weights = initial(&data, 0)?;
    for batch in BATCHES {
        let selected = subset(&data, &rows, batch)?;
        let replay = schedule(&data, &selected, batch)?;
        let plan = replay.decisions()?;
        let index = Index::new(&plan);
        assert_eq!(index.is_none(), batch == 10);
        let mut reference = plan.start(&weights, DecisionLoss::Huber)?;
        let mut fresh = plan.start(&weights, DecisionLoss::Huber)?;
        let mut full = plan.start(&weights, DecisionLoss::Huber)?;
        let mut fresh_cache = index.as_ref().map(|t| t.attach(&fresh));
        let mut full_cache = index.as_ref().map(|t| t.attach(&full));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for step in 1..=data.spec.steps {
            let loss = reference.advance()?.ok_or("missing loss")?;
            for (candidate, actual) in [
                (cache::fresh(&mut fresh, &mut fresh_cache)?, &fresh),
                (cache::step(&mut full, &mut full_cache)?, &full),
            ] {
                assert_eq!(
                    candidate.ok_or("short fit")?.huber.to_bits(),
                    loss.huber.to_bits()
                );
                assert_eq!(bits(&actual.work.targets), bits(&reference.work.targets));
                assert_eq!(
                    bits(&actual.work.activations),
                    bits(&reference.work.activations)
                );
                assert_eq!(bits(&actual.grad), bits(&reference.grad));
                assert_eq!(save(actual, vec![])?.state, save(&reference, vec![])?.state);
            }
            if step == 9 || step.is_multiple_of(PERIOD) {
                for run in [&mut reference, &mut fresh, &mut full] {
                    run.sync();
                }
            }
        }
        assert_eq!(full_cache.map(|c| c.refreshes), (batch != 10).then_some(3));
        assert_eq!(
            fresh_cache.map(|c| c.refreshes),
            (batch != 10).then_some(36)
        );
    }
    Ok(())
}
