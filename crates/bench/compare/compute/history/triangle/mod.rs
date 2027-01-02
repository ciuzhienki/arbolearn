//! One training trajectory. Only the offline comparators receive the stop dates.

use super::{DecisionLoss, DecisionPlan};
use crate::{Device, Mlp, MlpWeights};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;

#[allow(dead_code)]
mod average;
mod checks;
#[allow(dead_code)]
mod planning;
mod readout;
mod replay;
mod running;
mod sampling;
#[allow(dead_code)]
mod task;

use running::{KINDS, Running, dates};
use task::TRAIN;
type Table = [(f64, u16, u16); 90];
type ErrorResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    seeds: [u64; 4],
    throughput: bool,
    blind: bool,
    witness: bool,
    ends: [usize; 2],
    rotation: usize,
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |i, j| if q[j] > q[i] { j } else { i }) as u8
}

fn ns(start: Instant) -> u128 {
    start.elapsed().as_nanos()
}

fn timed<T>(sum: &mut u128, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    *sum += ns(start);
    result
}

fn bits(model: &MlpWeights) -> Vec<u32> {
    model.data.iter().map(|&x| (x as f32).to_bits()).collect()
}

fn fit(
    r: &Input,
    plan: &DecisionPlan<'_>,
    w: &MlpWeights,
    data: &replay::Data,
    resume: bool,
) -> ErrorResult<(Value, Value)> {
    let start = Instant::now();
    let mut run = plan.start(w, DecisionLoss::Huber)?;
    let mut training = ns(start);
    let mut reads = [0; 3];
    let mut averages: [Running; 3] = std::array::from_fn(|j| {
        timed(&mut reads[j], || {
            Running::new(KINDS[j], &run.state.online.weights)
        })
    });
    let mut precision_ns = 0;
    let mut precise = timed(&mut precision_ns, || {
        running::Audit::new(&run.state.online.weights)
    });
    let schedule = r.ends.map(dates);
    let menu: Vec<_> = (0..16).map(|i| [0, i]).collect();
    let mut windows = r.ends.map(|end| readout::Window::new(end, 0, &menu));
    let mut predictions = Vec::new();
    let mut picks = Vec::new();
    let mut trace = Vec::new();
    let mut times = Vec::new();
    let mut copies = 0;
    let mut unsupported = 0;
    let mut sync_ns = 0;
    let mut export_ns = 0;
    let mut audit_ns = 0;
    let mut restore_ns = 0;
    let mut huber = 0.;
    if r.witness {
        trace.push(bits(w));
    }
    for (i, observed) in data.observed.iter().enumerate() {
        let t = i + 1;
        let report = timed(&mut training, || run.advance())?.ok_or("short replay")?;
        huber += f64::from(report.huber);
        if t.is_multiple_of(14) {
            timed(&mut sync_ns, || run.sync());
            copies += 1;
        }
        for k in 0..3 {
            let j = (k + r.rotation) % 3;
            if averages[j].due(t) {
                timed(&mut reads[j], || {
                    averages[j].push(&run.state.online.weights)
                });
            }
        }
        timed(&mut precision_ns, || {
            precise.push(&run.state.online.weights)
        });
        timed(&mut audit_ns, || -> ErrorResult<()> {
            assert!(huber.is_finite() && run.state.online.weights.iter().all(|x| x.is_finite()));
            assert_eq!(run.work.lag_choices.len(), 20);
            let code = run
                .work
                .lag_choices
                .iter()
                .zip(observed)
                .rev()
                .fold(0u32, |m, (&a, &v)| {
                    assert!(a < 3);
                    unsupported += usize::from(a != usize::from(v));
                    3 * m + a as u32
                });
            picks.push(code);
            if r.witness {
                trace.push(bits(&run.state.shape.export(&run.state.online.weights)?));
            }
            Ok(())
        })?;
        if schedule.iter().any(|dates| dates.contains(&t)) {
            let model = timed(&mut export_ns, || {
                run.state.shape.export(&run.state.online.weights)
            })?;
            for win in &mut windows {
                win.read(t, &model, &mut run, plan, &data.query)?;
            }
        }
        if let Some(b) = r.ends.iter().position(|&n| n == t) {
            let (control, control_ns) = windows[b].finish(data.query.len());
            let mut forward = [0; 3];
            let mut scores = [const { Vec::new() }; 3];
            for k in 0..3 {
                let j = (k + r.rotation) % 3;
                scores[j] = timed(&mut forward[j], || {
                    let model = run.state.shape.export(averages[j].at(t))?;
                    let mut now = plan.start(&model, DecisionLoss::Huber)?;
                    readout::forecast(&mut now, &data.query)
                })?;
            }
            let mut precise_forward = 0;
            let check = timed(&mut precise_forward, || {
                let model = run.state.shape.export(&precise.at(t))?;
                let mut now = plan.start(&model, DecisionLoss::Huber)?;
                readout::forecast(&mut now, &data.query)
            })?;
            predictions.push(
                json!({"end":t,"copies":copies,"huber":huber.to_bits(),"outside":unsupported,
                "sample":control,"online":scores,"precision":check}),
            );
            times.push(json!([
                training,
                sync_ns,
                reads,
                export_ns,
                control_ns,
                forward,
                audit_ns,
                precision_ns,
                precise_forward
            ]));
            if b == 0 && resume {
                let start = Instant::now();
                let saved = (
                    run.checkpoint(),
                    averages.clone(),
                    windows.clone(),
                    precise.clone(),
                );
                drop(run);
                run = saved.0.resume()?;
                averages = saved.1;
                windows = saved.2;
                precise = saved.3;
                for average in &averages {
                    average.at(run.completed());
                }
                restore_ns = ns(start);
            }
        }
    }
    assert!(run.advance()?.is_none());
    Ok((
        json!({"picks":picks,"windows":predictions,"trace":trace}),
        json!({"windows":times,"restore":restore_ns}),
    ))
}

fn collect(r: &Input) -> ErrorResult<Value> {
    assert!((252..336).contains(&r.ends[0]) && (504..672).contains(&r.ends[1]));
    assert!(!r.blind && r.rotation < 3);
    let start = Instant::now();
    let w = Mlp::new(3, 32, 3, &Device::flex(), r.seeds[1])?.export()?;
    assert_eq!(w.data.len(), 227);
    let initial = ns(start);
    let data = replay::generate(r)?;
    let start = Instant::now();
    let plan = data.schedule.decisions()?;
    let prepare = ns(start);
    let (model, timing) = fit(r, &plan, &w, &data, true)?;
    let mut extra = 0;
    if r.witness {
        let reference = timed(&mut extra, || fit(r, &plan, &w, &data, false))?;
        assert_eq!(model, reference.0);
    }
    Ok(json!({"data":data.evidence,"model":model,
        "cost":{"initial":initial,"plan":prepare,"data":data.times,"fit":timing,"verification":extra}}))
}

#[test]
#[ignore = "requires a registered input"]
fn record() -> ErrorResult<()> {
    let input: Input = serde_json::from_reader(std::io::stdin().lock())?;
    println!("\nlag result {}", collect(&input)?);
    Ok(())
}
