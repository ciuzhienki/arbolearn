//! Compare replay timing with matched sampling allowances and policy evaluation after training.

#[path = "replay_budget/counts.rs"]
mod counts;
#[path = "replay_budget/crossover.rs"]
mod crossover;
#[path = "replay_budget/priority.rs"]
mod priority;
#[path = "replay_budget/tasks.rs"]
mod tasks;

use arbolearn::{
    rl::{
        Discrete, Transition,
        control::{QTable, TableLearner},
        mdp::Mdp,
        training::{Learner, ReplayConfig, ReplayTrainer},
    },
    root::Rule,
};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Obs = Discrete<usize, usize>;
type Row = Transition<Obs, usize, f64, usize>;
type Table = QTable<usize, usize>;
type Actions = Vec<Option<usize>>;

const HORIZON: usize = 100;
const CAPACITY: usize = 2048;
const MAX_BATCH: usize = 16;
const GAMMA: f64 = 0.97;
const SEEDS: u64 = 64;
const RATE: f64 = 0.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Collection {
    Coverage,
    Online,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Budget,
    Frequent,
    Deferred,
    Hand,
    Paced,
    Held,
}

impl Schedule {
    fn paced(self) -> bool {
        matches!(self, Self::Paced | Self::Held)
    }
}

const SCHEDULES: [Schedule; 4] = [
    Schedule::Budget,
    Schedule::Frequent,
    Schedule::Deferred,
    Schedule::Hand,
];

#[derive(Clone, Copy)]
struct Panel {
    name: &'static str,
    rows: usize,
    draws: usize,
    first_seed: u64,
}

const ALIGNED: Panel = Panel {
    name: "aligned",
    rows: 4096,
    draws: 8192,
    first_seed: 50_000,
};

const PARTIAL: Panel = Panel {
    name: "partial",
    rows: 4228,
    draws: 8451,
    first_seed: 51_000,
};

const CHECKS: [Panel; 4] = [
    Panel {
        first_seed: 61_000,
        ..ALIGNED
    },
    Panel {
        first_seed: 62_000,
        ..PARTIAL
    },
    Panel {
        name: "sparse",
        rows: 4_800,
        draws: 1_531,
        first_seed: 63_000,
    },
    Panel {
        name: "dense",
        rows: 4_379,
        draws: 17_619,
        first_seed: 64_000,
    },
];

impl Panel {
    // When a full batch fits, run it as soon as the budget has paid for
    // another one. Wait for a full batch of observations before starting.
    // This alternative can lose draws when the interval rounds up.
    fn paced(self) -> Result<ReplayConfig> {
        let plan = self.config(Schedule::Budget)?;
        let batch = plan.batch_size;
        if batch < MAX_BATCH.min(CAPACITY).min(self.rows.isqrt()) {
            return Ok(plan);
        }
        let cost = batch * self.rows;
        let every = cost.div_ceil(self.draws);
        Ok(ReplayConfig {
            warmup: batch.max(every),
            every,
            updates: (self.draws / cost).max(1),
            ..plan
        })
    }

    // Match both the budget's total update count and the row of its last
    // release. The fixed eight-row control only applies to the original panels.
    fn frequent_start(self, every: usize) -> Result<usize> {
        let plan = self.config(Schedule::Budget)?;
        let windows = self.rows / plan.every;
        let last = windows * plan.every;
        let warmup = plan
            .scheduled_updates(self.rows)
            .and_then(|calls| calls.checked_sub(1))
            .and_then(|gaps| gaps.checked_mul(every))
            .and_then(|elapsed| last.checked_sub(elapsed))
            .filter(|&n| (1..=CAPACITY).contains(&n));
        if plan.batch_size != MAX_BATCH || self.rows - last >= every {
            return Err("fixed control cannot match work".into());
        }
        warmup.ok_or_else(|| "fixed control cannot match final trigger".into())
    }

    fn config(self, rule: Schedule) -> Result<ReplayConfig> {
        const INTERVAL: usize = 8;
        match rule {
            Schedule::Paced | Schedule::Held => self.paced(),
            Schedule::Budget | Schedule::Deferred => Ok(ReplayConfig::from_budget(
                self.rows, self.draws, CAPACITY, MAX_BATCH,
            )?),
            Schedule::Hand | Schedule::Frequent => Ok(ReplayConfig {
                capacity: CAPACITY,
                warmup: if rule == Schedule::Hand {
                    128
                } else {
                    self.frequent_start(INTERVAL)?
                },
                every: INTERVAL,
                updates: 1,
                batch_size: MAX_BATCH,
            }),
        }
    }
}

#[derive(Default, Debug, PartialEq)]
struct Audit {
    rows: usize,
    draws: usize,
    updates: usize,
    first: usize,
    last: usize,
    drains: usize,
    age: usize,
    distinct: usize,
    tail_draws: usize,
    reward_sum: f64,
    positive: usize,
    half_return: f64,
    final_return: f64,
    half_policy: Actions,
    final_policy: Actions,
}

#[derive(Default)]
struct Time {
    drain: Duration,
    train: Duration,
}

// Share sampling, bootstrapping, and the work audit between the ordinary schedules and the experiment with a different rate for each pair.
trait LearningRate {
    fn base(&self) -> f64;
    fn apply(
        &mut self,
        learner: &mut TableLearner<'_, usize, usize>,
        batch: &[&Row],
    ) -> Result<usize>;
}

struct FixedRate(f64);

impl LearningRate for FixedRate {
    fn base(&self) -> f64 {
        self.0
    }

    fn apply(
        &mut self,
        learner: &mut TableLearner<'_, usize, usize>,
        batch: &[&Row],
    ) -> Result<usize> {
        Ok(learner.update(batch)?.len())
    }
}

// A target snapshot is chosen at an observation boundary, before drawing
// any of its new rows. Ordinary rate experiments still bind one learner
// per drain and never scan the replay window.
trait ReplayRule {
    fn begin(&mut self, _: &Table, _: &arbolearn::rl::Replay<Row>, _: usize) -> Result<()> {
        Ok(())
    }

    fn batches(&mut self, table: &mut Table) -> Result<impl FnMut(&[&Row]) -> Result<usize>>;
}

impl<R: LearningRate> ReplayRule for R {
    fn batches(&mut self, table: &mut Table) -> Result<impl FnMut(&[&Row]) -> Result<usize>> {
        let mut learner = table.learner(self.base(), GAMMA, Rule::GREEDY)?;
        Ok(move |batch: &[&Row]| self.apply(&mut learner, batch))
    }
}

impl Audit {
    fn drain(
        &mut self,
        trainer: &mut ReplayTrainer<Row>,
        table: &mut Table,
        drawn: &mut [bool],
        last_trigger: usize,
        rate: &mut impl ReplayRule,
    ) -> Result<()> {
        rate.begin(table, trainer.replay(), self.rows - self.last)?;
        let mut learn = rate.batches(table)?;
        let available = trainer.replay().len();
        let mut step = |batch: &[&Row]| -> Result<()> {
            let changes = learn(batch)?;
            if batch.is_empty() || batch.len() > MAX_BATCH || changes != batch.len() {
                return Err("wrong number of sampled or updated rows".into());
            }
            for row in batch {
                let age = (self.rows - 1).checked_sub(row.info).ok_or("future draw")?;
                if age >= available {
                    return Err("evicted row sampled".into());
                }
                let used = drawn.get_mut(row.info).ok_or("invalid row number")?;
                self.distinct += usize::from(!*used);
                *used = true;
                self.age += age;
                self.tail_draws += usize::from(row.info >= last_trigger);
            }
            if self.updates == 0 {
                self.first = self.rows;
            }
            self.last = self.rows;
            self.draws += changes;
            self.updates += 1;
            Ok(())
        };
        while trainer.update(&mut step)?.is_some() {}
        self.drains += 1;
        Ok(())
    }
}

fn run(
    model: &Mdp,
    panel: Panel,
    mode: Collection,
    rule: Schedule,
    seed: u64,
) -> Result<(Audit, Time)> {
    let (mut source, replay_seed) = tasks::source(model, mode, seed)?;
    run_with(model, panel, rule, replay_seed, |table, index| {
        source.next(table, index)
    })
}

fn run_with(
    model: &Mdp,
    panel: Panel,
    rule: Schedule,
    replay_seed: u64,
    next: impl FnMut(&Table, usize) -> Result<Row>,
) -> Result<(Audit, Time)> {
    run_with_rate(
        Some(model),
        panel,
        rule,
        replay_seed,
        next,
        &mut FixedRate(RATE),
    )
}

fn run_with_rate(
    evaluation: Option<&Mdp>,
    panel: Panel,
    rule: Schedule,
    replay_seed: u64,
    mut next: impl FnMut(&Table, usize) -> Result<Row>,
    rate: &mut impl ReplayRule,
) -> Result<(Audit, Time)> {
    let config = panel.config(rule)?;
    let drain_every = match rule {
        Schedule::Deferred => CAPACITY,
        Schedule::Held => panel.config(Schedule::Budget)?.every,
        _ => 1,
    };
    let triggers = 1 + (panel.rows - config.warmup) / config.every;
    let last_trigger = config.warmup + (triggers - 1) * config.every;
    let mut trainer = ReplayTrainer::new(config, replay_seed)?;
    let mut table = Table::default();
    let mut half = Table::default();
    let mut audit = Audit::default();
    let mut time = Time::default();
    let mut drawn = vec![false; panel.rows];
    let start = Instant::now();
    for index in 0..panel.rows {
        let row = next(&table, index)?;
        if evaluation.is_some() {
            audit.reward_sum += row.next.reward;
            audit.positive += usize::from(row.next.reward > 0.);
        }
        trainer.push(row);
        audit.rows += 1;
        let due = (trainer.completed() + trainer.pending()) * config.batch_size as u64;
        if due * panel.rows as u64 > trainer.seen() * panel.draws as u64 {
            return Err("over budget before the end of collection".into());
        }
        let boundary = audit.rows.is_multiple_of(drain_every) || audit.rows == panel.rows;
        if trainer.pending() > 0 && boundary {
            let begin = Instant::now();
            audit.drain(&mut trainer, &mut table, &mut drawn, last_trigger, rate)?;
            time.drain += begin.elapsed();
        }
        if evaluation.is_some() && audit.rows == panel.rows / 2 {
            half.clone_from(&table);
        }
    }
    time.train = start.elapsed();
    if trainer.seen() != panel.rows as u64
        || trainer.replay().len() != CAPACITY
        || trainer.pending() != 0
        || trainer.completed() != audit.updates as u64
        || audit.updates != triggers * config.updates
        || audit.draws != audit.updates * config.batch_size
        || audit.draws > panel.draws
        || (drain_every == 1 && audit.tail_draws > 0)
    {
        return Err("replay ledger mismatch".into());
    }
    if let Some(model) = evaluation {
        (audit.half_return, audit.half_policy) = tasks::score(model, &half)?;
        (audit.final_return, audit.final_policy) = tasks::score(model, &table)?;
    }
    Ok((audit, time))
}

fn compare(
    task: &str,
    model: &Mdp,
    panel: Panel,
    mode: Collection,
    seed: u64,
    mut rules: [Schedule; 4],
) -> Result<()> {
    // Rotate workloads without consuming a training draw.
    rules.rotate_left(seed as usize % SCHEDULES.len());
    let mut standard = None;
    let mut paced = None;
    let mut common = None;
    for rule in rules {
        let c = panel.config(rule)?;
        let (a, time) = run(model, panel, mode, rule, seed)?;
        if rule != Schedule::Hand {
            let matched = if rule.paced() {
                &mut paced
            } else {
                &mut standard
            };
            let work = (a.draws, a.updates, c.batch_size);
            if *matched.get_or_insert(work) != work {
                return Err("matched schedules used different work".into());
            }
        }
        if mode == Collection::Coverage {
            let rewards = (a.reward_sum, a.positive);
            if *common.get_or_insert(rewards) != rewards {
                return Err("coverage rewards diverged".into());
            }
        }
        let plan = format!(
            "{},{},{},{MAX_BATCH},{},{},{},{}",
            a.rows, panel.draws, c.capacity, c.warmup, c.every, c.updates, c.batch_size,
        );
        let usage = format!(
            "{},{},{},{},{},{},{},{},{}",
            a.draws,
            panel.draws - a.draws,
            a.updates,
            a.drains,
            a.first,
            a.last,
            a.distinct,
            a.age as f64 / a.draws as f64,
            a.tail_draws,
        );
        println!(
            "{},{task},{mode:?},{seed},{rule:?},{plan},{usage},{},{},{},{},{},{},{},{}",
            panel.name,
            a.positive,
            a.reward_sum,
            a.half_return,
            a.final_return,
            tasks::encode(&a.half_policy)?,
            tasks::encode(&a.final_policy)?,
            time.drain.as_nanos(),
            time.train.as_nanos(),
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    const USAGE: &str =
        "usage: replay_budget [--cadence|--crossover|--counts|--matched|--priority-floor]";
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (panels, rules): (&[Panel], _) = match args.as_slice() {
        [] => (&[ALIGNED, PARTIAL], SCHEDULES),
        [mode] if mode == "--cadence" => (
            &CHECKS,
            [
                Schedule::Budget,
                Schedule::Paced,
                Schedule::Held,
                Schedule::Deferred,
            ],
        ),
        [mode] if mode == "--crossover" => return crossover::experiment(),
        [mode] if mode == "--counts" => return counts::experiment(),
        [mode] if mode == "--matched" => return counts::matched(),
        [mode] if mode == "--priority-floor" => return priority::experiment(),
        _ => return Err(USAGE.into()),
    };
    let tasks = tasks::models()?;
    println!(
        "panel,task,collection,seed,schedule,rows,allowance,capacity,max_batch,warmup,every,per_trigger,batch,draws,unused,updates,drains,first,last,distinct,age,tail_draws,positive,reward_sum,half_return,final_return,half_policy,final_policy,drain_ns,train_ns"
    );
    for &panel in panels {
        for seed in panel.first_seed..panel.first_seed + SEEDS {
            for (task, model) in &tasks {
                for mode in [Collection::Coverage, Collection::Online] {
                    compare(task, model, panel, mode, seed, rules)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "replay_budget/target.rs"]
mod target;
#[cfg(test)]
#[path = "replay_budget/tests.rs"]
mod tests;
