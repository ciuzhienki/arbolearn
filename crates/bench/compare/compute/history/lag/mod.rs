//! Test-only access to the CPU fit. All clocks consume a common prepared replay.

use super::{DecisionLoss, DecisionPlan};
use crate::{Device, Mlp, MlpWeights};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;

#[allow(dead_code)]
mod average;
mod checks;
mod clock;
#[allow(dead_code)]
mod planning;
mod readout;
mod replay;
mod sampling;
#[allow(dead_code)]
mod task;

use task::TRAIN;
type Table = [(f64, u16, u16); 90];
type ErrorResult<T> = Result<T, Box<dyn std::error::Error>>;
const BUDGETS: [usize; 2] = [336, 672];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    seeds: [u64; 4],
    throughput: bool,
    blind: bool,
    witness: bool,
    rotation: usize,
    recipe: [Vec<[usize; 2]>; 2],
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

fn ns(start: Instant) -> u128 {
    start.elapsed().as_nanos()
}

fn timed<T>(sum: &mut u128, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    *sum += ns(start);
    out
}

fn bits(w: &MlpWeights) -> Vec<u32> {
    w.data.iter().map(|&v| (v as f32).to_bits()).collect()
}

fn fit(
    arm: usize,
    r: &Input,
    plan: &DecisionPlan<'_>,
    w: &MlpWeights,
    data: &replay::Data,
) -> ErrorResult<(Value, Value)> {
    let start = Instant::now();
    let mut run = plan.start(w, DecisionLoss::Huber)?;
    let mut history = clock::History::new(clock::ORDER[arm]);
    let mut windows: [_; 2] =
        std::array::from_fn(|i| readout::Window::new(BUDGETS[i], arm, &r.recipe[i]));
    let mut actions = Vec::new();
    let mut scores = Vec::new();
    let mut costs = Vec::new();
    let mut witness = Vec::new();
    let mut training = ns(start);
    let mut exports = 0;
    let mut feedback = 0;
    let mut trace_ns = 0;
    let mut unsupported = 0;
    let mut huber = 0.;
    let mut tail = 0.;
    for (i, observed) in data.observed.iter().enumerate() {
        let t = i + 1;
        let report = timed(&mut training, || run.advance())?.ok_or("short fit")?;
        timed(&mut feedback, || {
            history.after(t, &run.state.online.weights, &mut run.state.target)
        });
        let sample = BUDGETS.iter().any(|&n| readout::date(n, t).is_some());
        timed(&mut trace_ns, || -> ErrorResult<()> {
            assert_eq!(run.completed(), t);
            let picks = &run.work.lag_choices;
            assert_eq!(picks.len(), 20);
            let code = picks
                .iter()
                .zip(observed)
                .rev()
                .fold(0u32, |acc, (&a, &known)| {
                    assert!(a < 3);
                    unsupported += usize::from(usize::from(known) != a);
                    acc * 3 + a as u32
                });
            actions.push(code);
            if r.witness && (sample || [14, 21, 28, 35, 42].contains(&t)) {
                let (online, target) = run.models()?;
                witness.push(json!([t, bits(&online), bits(&target)]));
            }
            Ok(())
        })?;
        let loss = f64::from(report.huber);
        assert!(loss.is_finite());
        huber += loss;
        if (225..=336).contains(&t) || t > 560 {
            tail += loss;
        }
        if sample {
            let model = timed(&mut exports, || run.models())?.0;
            for win in &mut windows {
                win.read(t, &model, &mut run, plan, &data.query)?;
            }
        }
        if let Some(index) = BUDGETS.iter().position(|&n| n == t) {
            let (values, measured) = windows[index].finish(data.query.len());
            scores.push(json!({"end":t,"predictions":values,"outside":unsupported,
                "copies":history.copies,"huber":huber.to_bits(),"tail":tail.to_bits(),"last":report.huber.to_bits()}));
            costs.push(json!([training, feedback, exports, trace_ns, measured]));
            tail = 0.;
        }
    }
    assert!(run.advance()?.is_none());
    Ok((
        json!({"picks":actions,"windows":scores,"trace":witness}),
        json!(costs),
    ))
}

fn collect(r: &Input) -> ErrorResult<Value> {
    let start = Instant::now();
    let w = Mlp::new(3, 32, 3, &Device::flex(), r.seeds[1])?.export()?;
    assert_eq!(w.data.len(), 227);
    let init_ns = ns(start);
    let data = replay::generate(r)?;
    let start = Instant::now();
    let plan = data.schedule.decisions()?;
    let prepare_ns = ns(start);
    let mut results = vec![Value::Null; clock::ORDER.len()];
    let mut timings = results.clone();
    for i in 0..clock::ORDER.len() {
        let j = (i + r.rotation) % clock::ORDER.len();
        (results[j], timings[j]) = fit(j, r, &plan, &w, &data)?;
    }
    Ok(json!({"data":data.evidence,"arms":results,
        "cost":{"data":data.times,"initial":init_ns,"plan":prepare_ns,"arms":timings}}))
}

#[test]
#[ignore = "requires a registered input"]
fn record() -> ErrorResult<()> {
    let input: Input = serde_json::from_reader(std::io::stdin().lock())?;
    println!("\nlag result {}", collect(&input)?);
    Ok(())
}
