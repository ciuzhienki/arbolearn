//! A probe-free training stream. Only the eight completed means need model calls.

use super::*;
use selector::{N, Replay};

mod selector;

type Forecasts = [Vec<Vec<u32>>; 2];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    replay: u64,
    initial: u64,
    anchors: [[usize; 2]; 3],
    forecasts: Option<[Forecasts; 3]>,
}

fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn checks(weights: &[f64]) -> [f64; 2] {
    let mut result = [0.; 2];
    for (i, &w) in weights.iter().enumerate() {
        result[0] += w;
        result[1] += (f64::from((i % 17) as u32) - 8.) * w;
    }
    result
}

fn means() -> [Average; N] {
    [
        Weighting::Uniform,
        Weighting::Ema(0.125),
        Weighting::Ema(0.25),
        Weighting::Ema(0.5),
        Weighting::Swa(2),
        Weighting::Swa(3),
        Weighting::Swa(5),
        Weighting::Swa(7),
    ]
    .map(|rule| Average::new(rule, READS))
}

struct Models {
    horizon: usize,
    stream: [Average; N],
    points: Vec<[f64; 2]>,
    update_ns: u64,
    export_ns: u64,
}

impl Models {
    fn new(horizon: usize) -> Self {
        Self {
            horizon,
            stream: means(),
            points: Vec::new(),
            update_ns: 0,
            export_ns: 0,
        }
    }

    fn reads(&self, step: usize) -> bool {
        step >= self.horizon / 3 && step <= self.horizon && step.is_multiple_of(self.horizon / 12)
    }

    fn push(&mut self, data: &[f64], export: u64) -> Result<()> {
        let start = Instant::now();
        for model in &mut self.stream {
            model.push(data, &[])?;
        }
        self.update_ns += ns(start);
        self.export_ns += export;
        self.points.push(checks(data));
        Ok(())
    }

    fn predict(
        &self,
        input: &Source,
        plan: &DecisionPlan<'_>,
    ) -> Result<(Vec<Vec<u32>>, Value, u64)> {
        assert_eq!(self.points.len(), READS);
        let mut q = Vec::new();
        let mut projections = Vec::new();
        let mut snapshot = input.model.clone();
        let mut elapsed = 0;
        for average in &self.stream {
            let data = average.weights().ok_or("no model")?;
            projections.push(checks(data));
            let start = Instant::now();
            for (x, &w) in snapshot.data.iter_mut().zip(data) {
                *x = f64::from(w as f32);
            }
            let predictions = input.probe(&mut plan.start(&snapshot, DecisionLoss::Huber)?)?;
            elapsed += ns(start);
            q.push(
                predictions
                    .iter()
                    .flatten()
                    .map(|&v| (v as f32).to_bits())
                    .collect(),
            );
        }
        let evidence = json!({"q":q, "points":self.points,"projections":projections});
        Ok((q, evidence, elapsed))
    }
}

fn evaluate(
    replay: &Replay,
    menus: &[Vec<usize>],
    anchor: usize,
    q: &[Vec<u32>],
) -> Result<(Value, [u64; 4])> {
    let start = Instant::now();
    let policies = q
        .iter()
        .map(|v| selector::greedy(menus, v))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let greedy = ns(start);
    let start = Instant::now();
    let odd = replay.evaluate(&policies, 0..1)?;
    let even = replay.evaluate(&policies, 1..2)?;
    let selected = selector::choose(anchor, &[&odd, &even])?;
    let split = ns(start);
    let start = Instant::now();
    let pooled = replay.evaluate(&policies, 0..2)?;
    let comparison = selector::choose(anchor, &[&pooled])?;
    let combined = ns(start);
    let start = Instant::now();
    let tabular = replay.plan(menus)?;
    let planning = ns(start);
    Ok((
        json!({
            "cells":replay.cells().collect::<Vec<_>>(),
            "estimates":[odd,even,pooled],"selected":selected,"comparison":comparison,"tabular":tabular,
        }),
        [greedy, split, combined, planning],
    ))
}

// Calibration requires only the exact original replay tape. Do not allocate an optimizer or train.
fn replay_only(task: Task, seed: u64) -> Result<Problem> {
    Problem::new(Spec {
        task,
        seed,
        steps: END,
        hidden: 127,
        sync: 28,
        engine: Engine::Schedule,
        batch: match task {
            Task::Cliff => 148,
            Task::Lake => 44,
            Task::Inventory => 55,
        },
        ..Spec::default()
    })
}

fn one(
    task: Task,
    request: &Input,
    anchors: [usize; 2],
    prior: Option<&Forecasts>,
) -> Result<Value> {
    let original = if prior.is_some() {
        Some(replay_only(task, request.replay)?)
    } else {
        None
    };
    let input = if prior.is_none() {
        Some(Source::new(task, END, request.replay, request.initial)?)
    } else {
        None
    };
    let data = input
        .as_ref()
        .map(|source| &source.data)
        .or(original.as_ref())
        .ok_or("no replay")?;
    let plan = input
        .as_ref()
        .map(|source| source.schedule.decisions())
        .transpose()?;
    let mut optimizer = match (&input, &plan) {
        (Some(input), Some(plan)) => Some(plan.start(&input.model, DecisionLoss::Huber)?),
        _ => None,
    };
    let mut samples = data.observed_samples();
    let mut models = BUDGETS.map(Models::new);
    let mut outputs = Vec::new();
    let mut meters = Vec::new();
    let start = Instant::now();
    let mut replay = Replay::new(&data.legal)?;
    let mut build_ns = ns(start);
    let mut training_ns = 0;
    let mut shared_exports = 0;
    for step in 1..=END {
        if let Some(run) = &mut optimizer {
            let tick = Instant::now();
            run.advance()?.ok_or("short optimization")?;
            if step.is_multiple_of(28) {
                run.sync();
            }
            training_ns += ns(tick);
            if models.iter().any(|avg| avg.reads(step)) {
                let tick = Instant::now();
                let model = run.models()?.0;
                let elapsed = ns(tick);
                shared_exports += elapsed;
                for set in &mut models {
                    if set.reads(step) {
                        set.push(&model.data, elapsed)?;
                    }
                }
            }
        }
        let tick = Instant::now();
        for _ in 0..data.spec.batch {
            replay.add(step - 1, samples.next().ok_or("incomplete tape")?)?;
        }
        build_ns += ns(tick);
        for (index, (set, &anchor)) in models.iter().zip(&anchors).enumerate() {
            if set.horizon != step {
                continue;
            }
            replay.complete(step)?;
            let (scores, evidence, forward_ns) = match (&input, &plan, prior) {
                (Some(input), Some(plan), None) => set.predict(input, plan)?,
                (None, None, Some(old)) => (
                    old.get(index).ok_or("missing horizon")?.clone(),
                    Value::Null,
                    0,
                ),
                _ => return Err("mixed calibration and training".into()),
            };
            let (mut row, [greedy, split, pooled, planning]) =
                evaluate(&replay, &data.legal, anchor, &scores)?;
            row["end"] = json!(step);
            if prior.is_none() {
                row["predictions"] = evidence;
            }
            outputs.push(row);
            let bytes = if prior.is_none() {
                set.stream
                    .iter()
                    .map(Average::resident_bytes)
                    .sum::<usize>()
            } else {
                0
            };
            meters.push(json!({
                "table_ns":build_ns,"train_ns":training_ns,"shared_exports_ns":shared_exports,
                "exports_ns":set.export_ns,"updates_ns":set.update_ns,"forward_ns":forward_ns,
                "greedy_ns":greedy,"split_ns":split,"pooled_ns":pooled,"tabular_ns":planning,
                "table_bytes":replay.bytes(),"average_bytes":bytes,
            }));
        }
    }
    assert!(samples.next().is_none());
    Ok(json!({
        "spec":data.spec, "initial":request.initial, "legal":data.legal, "windows":outputs, "meters":meters,
    }))
}

#[test]
#[ignore = "materialize empirical transitions and score the policies"]
fn record() -> Result<()> {
    let request: Input = serde_json::from_reader(std::io::stdin().lock())?;
    println!();
    for (index, (task, anchors)) in [Task::Cliff, Task::Lake, Task::Inventory]
        .into_iter()
        .zip(request.anchors)
        .enumerate()
    {
        let prior = request.forecasts.as_ref().and_then(|sets| sets.get(index));
        println!("choice,{}", one(task, &request, anchors, prior)?);
    }
    Ok(())
}
