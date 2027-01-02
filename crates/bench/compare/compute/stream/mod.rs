//! Study online combinations of parameter vectors on the unchanged CPU learner.

use super::*;
use arbolearn_burn::{
    MlpWeights,
    dqn::plan::{CpuRun, DecisionLoss, DecisionPlan},
};
use average::{Average, Rule as Weighting};
use problem::Task;

mod average;
mod window;
use window::{Point, Window};

const END: usize = 1536;
const BUDGETS: [usize; 2] = [768, END];
const READS: usize = 9;
const TAIL: usize = 112;
type Table = [[f64; READS]; 2];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    replay: u64,
    initial: u64,
    tables: std::collections::BTreeMap<String, [[u64; READS]; 2]>,
}

impl Settings {
    fn tables_for(&self, task: &str, loss: &str) -> Result<[Option<Table>; 2]> {
        let mut result = [None, None];
        if self.tables.is_empty() {
            return Ok(result);
        }
        if self.tables.len() != 18 {
            return Err("incomplete development tables".into());
        }
        for (dest, end) in result.iter_mut().zip(BUDGETS) {
            let values = self
                .tables
                .get(&format!("{task}.{loss}.{end}"))
                .ok_or("missing coefficients")?;
            let table = values.map(|row| row.map(f64::from_bits));
            for row in table {
                if row.iter().any(|w| !(0. ..=1.).contains(w))
                    || (row.iter().sum::<f64>() - 1.).abs() > 1e-12
                {
                    return Err("invalid development weights".into());
                }
            }
            *dest = Some(table);
        }
        Ok(result)
    }
}

struct Source {
    data: Problem,
    inputs: Vec<f32>,
    schedule: Box<Plan>,
    model: MlpWeights,
    initial: u64,
}

impl Source {
    fn new(task: Task, steps: usize, replay: u64, initial: u64) -> Result<Self> {
        let data = Problem::new(Spec {
            task,
            batch: match task {
                Task::Cliff => 148,
                Task::Lake => 44,
                Task::Inventory => 55,
            },
            steps,
            seed: replay,
            engine: Engine::Schedule,
            hidden: 127,
            sync: 28,
            ..Spec::default()
        })?;
        let inputs = data
            .observations()?
            .into_iter()
            .flat_map(|row| row.state.iter().copied())
            .collect();
        let Prepared::Schedule(schedule, model) = Student::with_seed(&data, initial)?.prepared
        else {
            return Err("missing CPU schedule".into());
        };
        Ok(Self {
            data,
            inputs,
            schedule,
            model,
            initial,
        })
    }

    fn info(&self) -> Value {
        json!({
            "spec": self.data.spec,
            "legal": self.data.legal,
            "initial": self.initial,
            "parameters": self.model.data.len(),
        })
    }

    fn probe(&self, run: &mut CpuRun<'_>) -> Result<Vec<Vec<f64>>> {
        let output = run.predict(&self.inputs)?;
        let live = self.data.legal.iter().filter(|m| !m.is_empty());
        let dense = output.chunks_exact(self.data.output_width());
        assert_eq!(dense.len(), self.data.live.len());
        Ok(dense
            .zip(live)
            .map(|(values, menu)| menu.iter().map(|&a| f64::from(values[a])).collect())
            .collect())
    }
}

struct Fit<'a> {
    input: &'a Source,
    plan: &'a DecisionPlan<'a>,
    run: CpuRun<'a>,
    windows: Vec<Window>,
    loss: DecisionLoss,
}

impl<'a> Fit<'a> {
    fn new(
        input: &'a Source,
        plan: &'a DecisionPlan<'a>,
        loss: DecisionLoss,
        tables: [Option<Table>; 2],
    ) -> Result<Self> {
        let windows = BUDGETS
            .into_iter()
            .zip(tables)
            .filter(|&(t, _)| t <= input.data.spec.steps)
            .map(|(t, table)| Window::new(t, table))
            .collect();
        Ok(Self {
            input,
            plan,
            run: plan.start(&input.model, loss)?,
            windows,
            loss,
        })
    }

    fn step(&mut self, step: usize) -> Result<Option<Point>> {
        let update = self.run.advance()?.ok_or("short replay")?;
        assert_eq!(self.run.completed(), step);
        if step.is_multiple_of(28) {
            self.run.sync();
        }
        for window in &mut self.windows {
            if step <= window.end && step > window.end - TAIL {
                window.tail += f64::from(update.huber);
            }
        }
        if self.windows.iter().any(|w| w.needed(step)) {
            return Ok(Some(Point {
                model: self.run.models()?.0,
                q: self.input.probe(&mut self.run)?,
            }));
        }
        Ok(None)
    }

    fn resume(&mut self) -> Result<()> {
        self.run = self.run.checkpoint().resume()?;
        for window in &mut self.windows {
            window.resume()?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<Value>> {
        assert!(self.run.advance()?.is_none());
        self.windows
            .into_iter()
            .map(|window| window.finish(self.input, self.plan, self.loss))
            .collect()
    }
}

fn trial(
    inputs: [&Source; 2],
    plans: [&DecisionPlan<'_>; 2],
    loss: DecisionLoss,
    restart: Option<usize>,
    tables: [Option<Table>; 2],
) -> Result<Value> {
    let mut left = Fit::new(inputs[0], plans[0], loss, tables)?;
    let mut right = Fit::new(inputs[1], plans[1], loss, tables)?;
    assert_eq!(inputs[0].data.spec.steps, inputs[1].data.spec.steps);
    for step in 1..=inputs[0].data.spec.steps {
        match (left.step(step)?, right.step(step)?) {
            (None, None) => (),
            (Some(a), Some(b)) => {
                for (x, y) in left.windows.iter_mut().zip(&mut right.windows) {
                    if x.needed(step) {
                        x.update(step, &a, &b.q)?;
                        y.update(step, &b, &a.q)?;
                    }
                }
            }
            _ => return Err("unmatched probe".into()),
        }
        if restart == Some(step) {
            left.resume()?;
            right.resume()?;
        }
    }
    Ok(json!([left.finish()?, right.finish()?]))
}

fn collect_task(task: Task, settings: &Settings) -> Result<Value> {
    let replay = settings.replay;
    let initial = settings.initial;
    let label = match task {
        Task::Cliff => "cliff",
        Task::Lake => "lake",
        Task::Inventory => "inventory",
    };
    let first = Source::new(task, END, replay, initial)?;
    let second = Source::new(task, END, replay + 1, initial + 1)?;
    let left = first.schedule.decisions()?;
    let right = second.schedule.decisions()?;
    let mut trials = serde_json::Map::new();
    for (name, loss) in [
        ("huber", DecisionLoss::Huber),
        ("centered", DecisionLoss::Centered),
        ("ranking", DecisionLoss::Ranking),
    ] {
        let result = trial(
            [&first, &second],
            [&left, &right],
            loss,
            None,
            settings.tables_for(label, name)?,
        )?;
        trials.insert(name.to_string(), result);
    }
    Ok(json!({"inputs": [first.info(), second.info()], "trials": trials}))
}

#[test]
#[ignore = "train two independent replay streams with matched readouts"]
fn collect() -> Result<()> {
    let settings: Settings = serde_json::from_reader(std::io::stdin().lock())?;
    println!();
    for task in [Task::Cliff, Task::Lake, Task::Inventory] {
        println!("stream,{}", collect_task(task, &settings)?);
    }
    Ok(())
}

#[test]
fn resuming_the_learner_and_averages_preserves_all_readouts() -> Result<()> {
    let run = |steps, stop| {
        let a = Source::new(Task::Lake, steps, 1001, 3001)?;
        let b = Source::new(Task::Lake, steps, 1002, 3002)?;
        let p = a.schedule.decisions()?;
        let q = b.schedule.decisions()?;
        trial(
            [&a, &b],
            [&p, &q],
            DecisionLoss::Ranking,
            stop,
            [Some([[1. / 9.; 9]; 2]); 2],
        )
    };
    let full = run(END, None)?;
    assert_eq!(run(END, Some(579))?, full);
    let short = run(BUDGETS[0], Some(1))?;
    for side in [0, 1] {
        assert_eq!(short[side][0], full[side][0]);
    }
    Ok(())
}
