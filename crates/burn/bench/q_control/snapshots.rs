//! Audit checkpoint selection without giving the learner validation labels.
//! Each fit advances once through the same immutable replay schedule.
use super::*;
use arbolearn_burn::dqn::plan::DecisionLoss;
use problem::Task;

const STRIDE: usize = 128;
const FIRST: usize = 512;
const END: usize = 1536;
const WINDOW: usize = 112;

fn snapshots(data: &Problem, model_seed: u64) -> Result<Value> {
    let Prepared::Schedule(plan, initial) = Student::with_seed(data, model_seed)?.prepared else {
        return Err("missing CPU replay".into());
    };
    let prepared = plan.decisions()?;
    let rows = data.observations()?;
    let features: Vec<_> = rows.iter().flat_map(|s| s.state.iter().copied()).collect();
    let mut arms = Vec::new();
    for (name, loss) in [
        ("huber", DecisionLoss::Huber),
        ("ranking", DecisionLoss::Ranking),
    ] {
        for period in [14, 28] {
            let mut run = prepared.start(&initial, loss)?;
            let mut raw = [0.; WINDOW];
            let mut saved = Vec::new();
            while let Some(step) = run.advance()? {
                let t = run.completed();
                raw[(t - 1) % WINDOW] = f64::from(step.huber);
                if t.is_multiple_of(period) {
                    run.sync();
                }
                if t >= FIRST && t.is_multiple_of(STRIDE) {
                    let values = run.predict(&features)?;
                    let mut legal = Vec::with_capacity(data.spec.batch);
                    for (menu, q) in rows.iter().zip(values.chunks_exact(data.output_width())) {
                        for &action in &menu.actions {
                            legal.push(f64::from(q[action]));
                        }
                    }
                    if legal.len() != data.spec.batch {
                        return Err("checkpoint support changed".into());
                    }
                    let late = raw.iter().sum::<f64>() / WINDOW as f64;
                    saved.push(json!([t, late, legal]));
                }
            }
            if run.completed() != data.spec.steps
                || saved.len() != (data.spec.steps - FIRST) / STRIDE + 1
            {
                return Err("incomplete fit".into());
            }
            arms.push(json!([name, period, saved]));
        }
    }
    Ok(json!({"spec":data.spec,"model_seed":model_seed,"legal":data.legal,"arms":arms}))
}

fn case(task: Task, batch: usize, seed: u64, model: u64, steps: usize) -> Result<Value> {
    let data = Problem::new(Spec {
        task,
        batch,
        seed,
        engine: Engine::Schedule,
        steps,
        sync: 14,
        hidden: 127,
        ..Spec::default()
    })?;
    snapshots(&data, model)
}

#[test]
fn later_training_never_changes_an_earlier_readout() -> Result<()> {
    let short = case(Task::Lake, 44, 41, 73, FIRST)?;
    let long = case(Task::Lake, 44, 41, 73, FIRST + STRIDE)?;
    for index in 0..4 {
        assert_eq!(short["arms"][index][2][0], long["arms"][index][2][0]);
    }
    Ok(())
}

#[test]
#[ignore = "read nine checkpoints of each matched fit"]
fn collect() -> Result<()> {
    let read = |key, value: u64| -> Result<u64> {
        Ok(std::env::var(key)
            .unwrap_or_else(|_| value.to_string())
            .parse()?)
    };
    let replay = read("ARBOLEARN_REPLAY", 3_577_001)?;
    let initial = read("ARBOLEARN_INITIAL", 3_687_001)?;
    println!();
    for (task, batch) in [(Task::Cliff, 148), (Task::Lake, 44), (Task::Inventory, 55)] {
        println!("snapshot,{}", case(task, batch, replay, initial, END)?);
    }
    Ok(())
}
