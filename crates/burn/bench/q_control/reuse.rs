//! Timings for immutable replay reuse and exact CPU optimizer continuation.

use super::*;
use arbolearn_burn::{
    MlpWeights,
    dqn::plan::{DecisionLoss, DecisionPlan, MlpFit},
};
use problem::Task;

#[path = "exchange.rs"]
mod exchange;

fn replay(data: &Problem) -> Result<Plan> {
    let mut plan = Plan::new(data.input_width(), data.output_width(), data.config())?;
    for chunk in data.rows()?.chunks_exact(data.spec.batch) {
        plan.push(&chunk.iter().collect::<Vec<_>>())?;
    }
    Ok(plan)
}

fn cursor(
    plan: &DecisionPlan<'_>,
    initial: &MlpWeights,
    spec: Spec,
    interrupt: bool,
) -> Result<MlpFit> {
    let mut run = plan.start(initial, DecisionLoss::Huber)?;
    let mut updates = Vec::with_capacity(spec.steps);
    while let Some(loss) = run.advance()? {
        let step = run.completed() as u64;
        let synced = step.is_multiple_of(spec.sync);
        if synced {
            run.sync();
        }
        updates.push(Update {
            step,
            synced,
            loss: loss.huber,
        });
        if interrupt && step.is_multiple_of(64) && run.completed() < spec.steps {
            let checkpoint = run.checkpoint();
            drop(run);
            run = checkpoint.resume()?;
        }
    }
    let (online, target) = run.models()?;
    Ok(MlpFit {
        online,
        target,
        updates,
    })
}

fn check(actual: &MlpFit, expected: &MlpFit) {
    assert_eq!(actual, expected);
    for (x, y) in actual.updates.iter().zip(&expected.updates) {
        assert_eq!(x.loss.to_bits(), y.loss.to_bits());
    }
    for (x, y) in actual
        .online
        .data
        .iter()
        .chain(&actual.target.data)
        .zip(expected.online.data.iter().chain(&expected.target.data))
    {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

fn profiles() -> [(&'static str, Spec); 3] {
    [
        (Task::Cliff, "cliff", 148),
        (Task::Lake, "lake", 44),
        (Task::Inventory, "inventory", 55),
    ]
    .map(|(task, name, batch)| {
        (
            name,
            Spec {
                task,
                batch,
                engine: Engine::Schedule,
                steps: 1024,
                sync: 14,
                seed: 4_387_001,
                hidden: 127,
                ..Spec::default()
            },
        )
    })
}

fn initial(data: &Problem, offset: u64) -> Result<MlpWeights> {
    Ok(Mlp::new(
        data.input_width(),
        data.spec.hidden,
        data.output_width(),
        &default_device(),
        4_497_000 + offset,
    )?
    .export()?)
}

#[test]
#[ignore = "run serially for CPU replay and continuation costs"]
fn profile() -> Result<()> {
    println!();
    for (name, spec) in profiles() {
        let data = Problem::new(spec)?;
        let start = Instant::now();
        let schedule = replay(&data)?;
        let plan = schedule.decisions()?;
        let setup = elapsed(start);
        for iteration in 0..=12 {
            let initial = initial(&data, iteration)?;
            let mut order = ["reference", "rebuild", "reuse", "resume"];
            order.rotate_left((iteration % 4) as usize);
            let mut previous = None;
            for path in order {
                let start = Instant::now();
                let fit = match path {
                    "reference" => schedule.fit_cpu(&initial)?,
                    "rebuild" => cursor(&replay(&data)?.decisions()?, &initial, spec, false)?,
                    "reuse" => cursor(&plan, &initial, spec, false)?,
                    "resume" => cursor(&plan, &initial, spec, true)?,
                    _ => unreachable!(),
                };
                let elapsed = elapsed(start);
                if let Some(reference) = &previous {
                    check(&fit, reference);
                }
                if iteration != 0 {
                    let last = fit.updates.last().ok_or("empty fit")?;
                    println!(
                        "reuse,{name},{iteration},{path},{setup},{elapsed},{},{}",
                        last.step,
                        last.loss.to_bits()
                    );
                }
                previous = Some(fit);
            }
        }
    }
    Ok(())
}

// Time the full group, including creation and destruction of every plan.
// For a single fit both paths execute the very same work.
fn timed_group(
    data: &Problem,
    models: &[MlpWeights],
    per_plan: usize,
) -> Result<(u64, u64, Vec<MlpFit>)> {
    let mut fits = Vec::with_capacity(models.len());
    let mut setup = 0;
    let start = Instant::now();
    for group in models.chunks(per_plan) {
        let prepare = Instant::now();
        let schedule = replay(data)?;
        let plan = schedule.decisions()?;
        setup += elapsed(prepare);
        for model in group {
            fits.push(cursor(&plan, model, data.spec, false)?);
        }
    }
    Ok((setup, elapsed(start), fits))
}

#[test]
#[ignore = "run serially for paired CPU costs including replay preparation"]
fn setup_profile() -> Result<()> {
    println!();
    for (name, spec) in profiles() {
        let data = Problem::new(spec)?;
        for trial in 0..=12 {
            let mut models = Vec::new();
            for i in 0..4 {
                let offset = if trial == 0 {
                    0
                } else {
                    (trial - 1 + i) % 12 + 1
                };
                models.push(initial(&data, offset)?);
            }
            let mut sizes = [1, 2, 4];
            sizes.rotate_left((trial % 3) as usize);
            for (index, size) in sizes.into_iter().enumerate() {
                let mut order = [("rebuild", 1), ("reuse", size)];
                order.rotate_left((trial as usize + index) % 2);
                let mut previous = None;
                for (path, per_plan) in order {
                    let (setup, total, fits) = timed_group(&data, &models[..size], per_plan)?;
                    assert_eq!(fits.len(), size);
                    if let Some(reference) = &previous {
                        for (fit, expected) in fits.iter().zip(reference) {
                            check(fit, expected);
                        }
                    }
                    if trial != 0 {
                        print!(
                            "setup,{name},{trial},{size},{path},{setup},{total},{}",
                            spec.steps
                        );
                        for fit in &fits {
                            let last = fit.updates.last().ok_or("empty fit")?;
                            assert_eq!(last.step, spec.steps as u64);
                            print!(",{}", last.loss.to_bits());
                        }
                        println!();
                    }
                    previous = Some(fits);
                }
            }
        }
    }
    Ok(())
}
