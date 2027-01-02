//! Give the target score table exactly one owner of copy, restore, and update.

use super::{
    Case, CpuRun, DecisionLoss, DecisionPlan, Index, Losses, MlpSchedule, MlpWeights, Result, Rule,
    TASKS, cache, initial, objective, schedule,
};
use crate::{DqnConfig, dqn::Row};
use arbolearn::rl::{Discrete, Step};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Transfer {
    Cold, // Restored weights may differ even at a regular boundary.
    Same, // Creation or an explicit copy by this owner.
    Held, // The table belongs to the current target.
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Cursor,
    Fresh,
    Cache,
    Owned,
}

struct Job<'a> {
    cursor: CpuRun<'a>,
    cache: Option<cache::Cache<'a>>,
    method: Path,
    transfer: Transfer,
}

impl Job<'_> {
    fn advance(&mut self) -> Result<Option<Losses>> {
        if self.transfer == Transfer::Same {
            debug_assert!(
                self.cursor
                    .state
                    .online
                    .weights
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(self.cursor.state.target.iter().map(|x| x.to_bits()))
            );
        }
        let loss = match self.method {
            Path::Cursor => self.cursor.advance()?,
            Path::Fresh => cache::fresh(&mut self.cursor, &mut self.cache)?,
            Path::Cache => cache::step(&mut self.cursor, &mut self.cache)?,
            Path::Owned => cache::owned(self.transfer, &mut self.cursor, &mut self.cache)?,
        };
        if loss.is_some() {
            self.transfer = Transfer::Held;
        }
        Ok(loss)
    }

    fn sync(&mut self) {
        self.cursor.sync();
        self.transfer = Transfer::Same;
    }
}

struct Factory<'a> {
    plan: &'a DecisionPlan<'a>,
    index: Option<Index>,
    method: Path,
}

impl<'a> Factory<'a> {
    fn new(plan: &'a DecisionPlan<'a>, method: Path) -> Self {
        let index = if method == Path::Cursor {
            None
        } else {
            Index::new(plan)
        };
        Self {
            plan,
            index,
            method,
        }
    }

    fn restore<'b>(&'b self, cursor: CpuRun<'b>) -> Job<'b> {
        assert!(std::ptr::eq(self.plan, cursor.state.plan));
        let cache = self.index.as_ref().map(|idx| {
            if self.method == Path::Owned {
                idx.attach_owned(&cursor)
            } else {
                idx.attach(&cursor)
            }
        });
        Job {
            cursor,
            cache,
            transfer: Transfer::Cold,
            method: self.method,
        }
    }

    fn start(&self, model: &MlpWeights, objective: DecisionLoss) -> Result<Job<'_>> {
        let mut job = self.restore(self.plan.start(model, objective)?);
        job.transfer = Transfer::Same;
        Ok(job)
    }
}

fn compare(a: &CpuRun<'_>, b: &CpuRun<'_>) {
    let x = &a.state.online;
    let y = &b.state.online;
    assert_eq!((a.completed(), x.updates), (b.completed(), y.updates));
    for (left, right) in [
        (&x.weights, &y.weights),
        (&x.first, &y.first),
        (&x.second, &y.second),
        (&a.state.target, &b.state.target),
    ] {
        assert!(
            left.iter()
                .map(|x| x.to_bits())
                .eq(right.iter().map(|x| x.to_bits()))
        );
    }
}

struct Reference {
    bits: Vec<(u32, u32)>,
    models: (MlpWeights, MlpWeights),
}

impl Reference {
    fn check(&self, reports: &[Losses], models: &(MlpWeights, MlpWeights)) {
        assert!(
            self.bits.iter().copied().eq(reports
                .iter()
                .map(|r| (r.huber.to_bits(), r.objective.to_bits())))
        );
        for (expected, actual) in [(&self.models.0, &models.0), (&self.models.1, &models.1)] {
            assert_eq!(expected, actual);
            assert!(
                expected
                    .data
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(actual.data.iter().map(|x| x.to_bits()))
            );
        }
    }
}

fn verify(
    plan: &DecisionPlan<'_>,
    model: &MlpWeights,
    loss: DecisionLoss,
    copies: &[usize],
    restarts: &[usize],
) -> Result<Reference> {
    let mut history = Vec::new();
    let factories =
        [Path::Cursor, Path::Fresh, Path::Cache, Path::Owned].map(|m| Factory::new(plan, m));
    let mut jobs = factories
        .iter()
        .map(|f| f.start(model, loss))
        .collect::<Result<Vec<_>>>()?;
    let mut cold = 0;
    for step in 1..=plan.replay.batches.len() {
        let mut first = None;
        for job in &mut jobs {
            let report = job.advance()?.ok_or("missing update")?;
            let bits = (report.huber.to_bits(), report.objective.to_bits());
            assert_eq!(first.get_or_insert(bits), &bits);
            if copies.contains(&step) {
                job.sync();
            }
        }
        history.push(first.ok_or("missing reference")?);
        let reference = &jobs.first().ok_or("missing cursor")?.cursor;
        for job in jobs.iter().skip(1) {
            let run = &job.cursor;
            compare(reference, run);
            for (left, right) in [
                (&reference.work.targets, &run.work.targets),
                (&reference.predictions, &run.predictions),
                (&reference.grad, &run.grad),
                (&reference.slopes, &run.slopes),
                (&reference.work.activations, &run.work.activations),
            ] {
                assert!(
                    left.iter()
                        .map(|x| x.to_bits())
                        .eq(right.iter().map(|x| x.to_bits())),
                    "step {step}, {:?}",
                    job.method
                );
            }
        }
        if restarts.contains(&step) {
            for (job, factory) in jobs.iter_mut().zip(&factories) {
                if job.method == Path::Owned
                    && let Some(table) = &job.cache
                {
                    cold += table.refreshes;
                }
                *job = factory.restore(job.cursor.checkpoint().resume()?);
            }
        }
    }
    for job in &mut jobs {
        assert_eq!(job.advance()?, None);
        if job.method == Path::Owned
            && let Some(table) = &job.cache
        {
            let resumed = (1..plan.replay.batches.len())
                .filter(|step| restarts.contains(step))
                .count();
            assert_eq!(cold + table.refreshes, resumed);
        }
    }
    Ok(Reference {
        bits: history,
        models: jobs.first().ok_or("missing cursor")?.cursor.models()?,
    })
}

fn small(rule: Rule, overflow: bool) -> Result<MlpSchedule> {
    let mut replay = MlpSchedule::new(
        1,
        2,
        DqnConfig {
            rule,
            sync_every: 3,
            ..DqnConfig::default()
        },
    )?;
    for t in 0..9 {
        let make = |x: f32, action, reward| Row {
            observation: Discrete::new([x], [0, 1]),
            action,
            info: (),
            next: if action == 1 && x < 0. {
                Step::terminal(Discrete::new([0.], []), reward)
            } else {
                Step::new(
                    Discrete::new(
                        [if overflow && t == 5 { 3. } else { -x }],
                        if t % 2 == 0 { [1, 0] } else { [0, 1] },
                    ),
                    reward,
                )
            },
        };
        let a = make(-1., 0, 0.5);
        let b = make(1., 1, 0.);
        let c = make(-1., 1, -0.25);
        let d = make(1., 0, 0.125);
        if overflow {
            replay.push(&[&a, &b])?;
        } else {
            replay.push(&[&a, &b, &c, &d])?;
        }
    }
    Ok(replay)
}

fn tiny_model() -> MlpWeights {
    MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![0.25, 0.5, 0.25, 0.25, 0., 0.],
    }
}

#[test]
fn owner_ties_manual_copies_and_restarts() -> Result<()> {
    for rule in [Rule::Dqn, Rule::Double] {
        for overflow in [false, true] {
            let replay = small(rule, overflow)?;
            let plan = replay.decisions()?;
            assert_eq!(Index::new(&plan).is_none(), overflow);
            for loss in [DecisionLoss::Huber, DecisionLoss::Ranking] {
                // Step three is a nominal boundary without a copy. Step four copies.
                verify(&plan, &tiny_model(), loss, &[1, 4, 5, 8], &[3, 4, 7, 9])?;
                verify(
                    &plan,
                    &tiny_model(),
                    loss,
                    &(1..=9).collect::<Vec<_>>(),
                    &[],
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn owner_failure_does_not_commit() -> Result<()> {
    let replay = small(Rule::Double, false)?;
    let plan = replay.decisions()?;
    let factory = Factory::new(&plan, Path::Owned);
    for source in [Transfer::Same, Transfer::Held, Transfer::Cold] {
        let mut job = factory.start(&tiny_model(), DecisionLoss::Huber)?;
        job.advance()?;
        if source == Transfer::Cold {
            job = factory.restore(job.cursor.checkpoint().resume()?);
        }
        let mut healthy = job.cursor.checkpoint().resume()?;
        // Finite weights produce non-finite scores on the next batch.
        job.cursor
            .state
            .online
            .weights
            .copy_from_slice(&[0., 1e25, 1e25, 1e25, 0., 0.]);
        if source == Transfer::Same {
            job.sync();
        }
        let saved = job.cursor.checkpoint().resume()?;
        let held = job.cache.as_ref().ok_or("missing table")?.target_bits();
        for attempt in 1..=2 {
            assert!(job.advance().is_err());
            assert_eq!(job.transfer, source);
            compare(&saved, &job.cursor);
            let table = job.cache.as_ref().ok_or("missing table")?;
            assert_eq!(
                table.refreshes,
                if source == Transfer::Cold { attempt } else { 0 }
            );
            if source == Transfer::Held {
                assert_eq!(held, table.target_bits());
            }
        }
        job.cursor
            .state
            .online
            .weights
            .clone_from(&healthy.state.online.weights);
        if source == Transfer::Same {
            job.sync();
            healthy.sync();
        }
        assert_eq!(job.advance()?, healthy.advance()?);
        compare(&healthy, &job.cursor);
    }
    Ok(())
}

#[test]
#[ignore = "development only, requires explicit inputs"]
fn owner_probe() -> Result<()> {
    let get = |name| std::env::var(name);
    let position = get("HEADS_TASK")?.parse::<usize>()?;
    let &task = TASKS.get(position).ok_or("task")?;
    let seed = get("HEADS_SEED")?.parse()?;
    let steps = get("HEADS_STEPS")?.parse()?;
    let period = get("HEADS_PERIOD")?.parse::<usize>()?;
    let k = get("HEADS_MODEL")?.parse::<usize>()?;
    if ![2, 7].contains(&period) || k != 0 || steps != 336 || seed != 6_732_301 + position as u64 {
        return Err("unsupported setup".into());
    }
    let data = Case { task, seed, steps }.data()?;
    let weights = initial(&data, k)?;
    let loss = objective(k);
    let mut replay = schedule(&data)?;
    replay.config.sync_every = period as u64;
    let plan = replay.decisions()?;
    let copies = (period..=steps).step_by(period).collect::<Vec<_>>();
    let reference = verify(
        &plan,
        &weights,
        loss,
        &copies,
        &[1, period, period + 1, steps - 1],
    )?;
    println!("HEADS verified");
    for arm in get("HEADS_ORDER")?.chars() {
        let method = match arm {
            'C' => Path::Cursor,
            'F' => Path::Fresh,
            'A' | 'B' => Path::Cache,
            'O' => Path::Owned,
            _ => return Err("unsupported arm".into()),
        };
        let start = Instant::now();
        let mut input = schedule(&data)?;
        input.config.sync_every = period as u64;
        let plan = input.decisions()?;
        let factory = Factory::new(&plan, method);
        let mut job = factory.start(&weights, loss)?;
        let begin = start.elapsed();
        let mut updates = Vec::with_capacity(steps);
        for step in 1..=steps {
            updates.push(job.advance()?.ok_or("missing update")?);
            if step.is_multiple_of(period) {
                job.sync();
            }
        }
        let learned = start.elapsed();
        let models = job.cursor.models()?;
        let calls = job.cache.as_ref().map(|c| c.refreshes);
        drop(job);
        drop(factory);
        drop(plan);
        drop(input);
        let elapsed = start.elapsed();
        reference.check(&updates, &models);
        let expected = match method {
            Path::Owned => Some(0),
            Path::Cursor => None,
            Path::Cache => Some(steps / period),
            Path::Fresh => Some(steps),
        };
        assert_eq!(calls, expected);
        let calls = calls.unwrap_or(0);
        println!(
            "HEADS {arm} {} {} {} {calls}",
            begin.as_nanos(),
            learned.as_nanos(),
            elapsed.as_nanos()
        );
    }
    Ok(())
}
