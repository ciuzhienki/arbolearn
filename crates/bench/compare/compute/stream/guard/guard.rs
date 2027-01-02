//! Test a final fallback without changing either online accumulator.

use super::*;
use std::collections::BTreeMap;

fn select<T>(mass: f64, stable: T, uniform: T) -> Result<T> {
    if !(1.0..=READS as f64).contains(&mass) || mass.fract() != 0.0 {
        return Err("invalid retained length".into());
    }
    Ok(if mass == 1. { uniform } else { stable })
}

fn readout<'a>(averages: &Value, name: &'a str) -> Result<&'a str> {
    let mass = averages
        .get(name)
        .and_then(|row| row.get("trace"))
        .and_then(|trace| trace.get(READS - 1))
        .and_then(|pair| pair.get(1))
        .and_then(Value::as_f64)
        .ok_or("missing stability mass")?;
    select(mass, name, "uniform")
}

// Training already evaluates both candidate models. Record the chosen identity without a duplicate score.
fn compact(windows: &Value) -> Result<Value> {
    let mut frames = BTreeMap::new();
    let mut output = Vec::new();
    for window in windows.as_array().ok_or("expected windows")? {
        let data = window.as_object().ok_or("missing window")?;
        let mut averages = data.get("averages").ok_or("missing averages")?.clone();
        let means = averages.as_object_mut().ok_or("missing mean scores")?;
        for method in ["confidence", "neutral", "surprise", "exchange_confidence"] {
            means.remove(method).ok_or("unexpected readouts")?;
        }
        let own = readout(&averages, "stable")?;
        let peer = readout(&averages, "exchange_stable")?;
        output.push(json!({
            "end":data.get("end").ok_or("missing budget")?,
            "tail":data.get("tail").ok_or("missing tail loss")?,
            "averages":averages,
            "guard":own,
            "exchange":peer,
        }));
        let checks = data
            .get("checkpoints")
            .and_then(Value::as_array)
            .ok_or("no checkpoints")?;
        for frame in checks {
            let key = frame.get("step").and_then(Value::as_u64).ok_or("step")?;
            if let Some(previous) = frames.insert(key, frame) {
                assert_eq!(previous, frame);
            }
        }
    }
    Ok(json!({"checkpoints":frames.into_values().collect::<Vec<_>>(),"windows":output}))
}

fn pair(task: Task, settings: &Settings) -> Result<Value> {
    let a = Source::new(task, END, settings.replay, settings.initial)?;
    let b = Source::new(task, END, settings.replay + 1, settings.initial + 1)?;
    let left = a.schedule.decisions()?;
    let right = b.schedule.decisions()?;
    let results = trial(
        [&a, &b],
        [&left, &right],
        DecisionLoss::Huber,
        None,
        [None; 2],
    )?;
    let mut runs = Vec::new();
    for trial in results.as_array().ok_or("missing fits")? {
        runs.push(compact(trial)?);
    }
    Ok(json!({"inputs":[a.info(), b.info()], "runs":runs}))
}

#[test]
#[ignore = "train the new Huber panels"]
fn collect_guard() -> Result<()> {
    let settings: Settings = serde_json::from_reader(std::io::stdin().lock())?;
    assert!(settings.tables.is_empty());
    println!();
    for task in [Task::Cliff, Task::Lake, Task::Inventory] {
        println!("guard,{}", pair(task, &settings)?);
    }
    Ok(())
}

#[test]
fn a_last_reset_uses_the_parallel_uniform_model() -> Result<()> {
    for reset in [false, true] {
        let mut ordinary = Average::new(Weighting::Stable, READS);
        let mut uniform = Average::new(Weighting::Uniform, READS);
        for index in 0..READS {
            let model = [index as f64];
            let swap = index == 2 || (reset && index == 8);
            ordinary.push(&model, &[if swap { vec![0., 1.] } else { vec![1., 0.] }])?;
            uniform.push(&model, &[])?;
        }
        let final_weights = select(ordinary.mass(), ordinary.weights(), uniform.weights())?;
        assert_eq!(ordinary.mass(), if reset { 1. } else { 6. });
        assert_eq!(
            final_weights.ok_or("empty average")?,
            &[if reset { 4. } else { 5.5 }]
        );
    }
    for invalid in [0., 1.5, 10., f64::NAN] {
        assert!(select(invalid, (), ()).is_err());
    }
    Ok(())
}
