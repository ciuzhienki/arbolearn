//! Ask a one-step UCT root which computation to buy before the next review.
//! Run with the tuning feature. Work units are logical operations, not time.
mod common;
use arbolearn::{
    rl::{
        EpisodeStart, Replay, Transition,
        mdp::{Empirical, Mdp},
    },
    rng::Rng,
    root::Reservation,
    sampled::WorkRoot,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use arbolearn_validation::PairedGate;
use common::{GAMMA, Grid, HORIZON, Obs, Result, Row, Table, rollout, score, test};
use std::num::NonZeroU64;

const BUDGET: u64 = 1 << 16;
const PROBES: usize = 8;
const PAIRS: usize = 128;
const SCREEN: u64 = (3 * PROBES * HORIZON) as u64;
const RATE: f64 = 0.5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    Collect,
    Train,
    Plan,
    Replan,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Job {
    stage: Stage,
    sweeps: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Schedule {
    Adaptive,
    Balanced,
    ZeroGain,
    FixedBalanced,
    Reuse,
    FixedReuse,
    Linked,
    FixedLinked,
    Relative,
    Refresh,
    Cyclic,
    Replay,
    Model,
}

impl Schedule {
    fn balanced(self) -> bool {
        matches!(
            self,
            Self::Balanced | Self::FixedBalanced | Self::ZeroGain | Self::Reuse | Self::FixedReuse
        )
    }

    fn feedback(self, marginal: f64, relative: f64) -> f64 {
        match self {
            Self::Relative => relative,
            // Screening and confirmation still use actual scores and pay for every rollout.
            Self::ZeroGain => 0.,
            _ => marginal,
        }
    }
}

const ORIGINAL: &[Schedule] = &[
    Schedule::Replay,
    Schedule::Model,
    Schedule::Refresh,
    Schedule::Linked,
    Schedule::FixedLinked,
    Schedule::Balanced,
    Schedule::FixedBalanced,
    Schedule::Relative,
    Schedule::Cyclic,
    Schedule::Adaptive,
];

const FEEDBACK: &[Schedule] = &[
    Schedule::Balanced,
    Schedule::ZeroGain,
    Schedule::FixedBalanced,
];

const REUSE: &[Schedule] = &[
    Schedule::Balanced,
    Schedule::Reuse,
    Schedule::FixedBalanced,
    Schedule::FixedReuse,
];

// Reserve one unit per scheduling slot on each admitted job, even when
// selection skips some quotes. Charge one per transition, update, model
// outcome or checked action too.
#[derive(Default, Clone, Debug, PartialEq)]
struct Ledger {
    real: u64,
    updates: u64,
    outcomes: u64,
    reviews: u64,
    checks: u64,
    scans: u64,
    decisions: u64,
    // Diagnostic only. These transitions were never executed.
    saved: u64,
}

impl Ledger {
    fn cost(&self) -> u64 {
        self.real + self.updates + self.outcomes + self.reviews + self.checks + self.scans
    }
}

struct Study {
    source: Mdp,
    views: Vec<Obs>,
    rows: usize,
    data: Replay<Row>,
    fit: Empirical,
    model: Option<Mdp>,
    learner: Table,
    selected: Table,
    selected_current: bool,
    reuse: bool,
    collect: Rng,
    train: Rng,
    validate: Rng,
    bill: Ledger,
}

impl Study {
    fn new(source: Mdp, rng: &mut Rng) -> Result<Self> {
        let views = (0..source.states())
            .map(|s| Obs::new(s, source.legal(s).unwrap_or_default()))
            .collect::<Vec<_>>();
        let rows = views.iter().map(|o| o.actions.len()).sum::<usize>();
        let mut study = Self {
            fit: Empirical::new(source.states(), source.actions())?,
            source,
            views,
            rows,
            data: Replay::new((8 * rows).try_into()?),
            model: None,
            learner: Table::default(),
            selected: Table::default(),
            selected_current: true,
            reuse: false,
            collect: rng.fork(),
            train: rng.fork(),
            validate: rng.fork(),
            bill: Ledger::default(),
        };
        // The same one-visit coverage and fallback precede all schedules.
        study.collect()?;
        study.selected = study.learner.clone();
        Ok(study)
    }

    fn collect(&mut self) -> Result<()> {
        self.model = None;
        for obs in &self.views {
            for &action in &obs.actions {
                let next = self.source.sample(obs.state, action, &mut self.collect)?;
                let row = Transition {
                    observation: obs.clone(),
                    action,
                    info: (),
                    next,
                };
                self.fit.observe(&row)?;
                self.learner.q_learning(&row, RATE, GAMMA)?;
                self.data.push(row);
            }
        }
        self.bill.real += self.rows as u64;
        self.bill.updates += self.rows as u64;
        Ok(())
    }

    fn train(&mut self) -> Result<()> {
        let batch = self
            .data
            .sample(&mut self.train, self.rows)
            .ok_or("empty replay")?;
        for row in batch {
            self.learner.q_learning(row, RATE, GAMMA)?;
        }
        self.bill.updates += self.rows as u64;
        Ok(())
    }

    fn plan(&mut self) -> Result<()> {
        // Reuse a snapshot of the fitted model until the next collection.
        if self.model.is_none() {
            self.model = Some(self.fit.snapshot(self.source.start())?);
            self.bill.outcomes += self.fit.outcome_count() as u64;
        }
        let model = self.model.as_ref().ok_or("missing snapshot")?;
        let leaf: Vec<_> = self
            .views
            .iter()
            .map(|o| self.learner.greedy_value(o).unwrap_or_default())
            .collect();
        for obs in &self.views {
            for &action in &obs.actions {
                let q = model.action_value(obs.state, action, GAMMA, &leaf)?;
                self.learner.set(obs.state, action, q)?;
                self.bill.outcomes += model
                    .outcomes(obs.state, action)
                    .ok_or("missing row")?
                    .len() as u64;
            }
        }
        self.bill.updates += self.rows as u64;
        Ok(())
    }

    fn price(&self, stage: Stage) -> (u64, u64) {
        let rows = self.rows as u64;
        let edges = self.fit.outcome_count() as u64;
        match stage {
            Stage::Collect => (2 * rows, 0),
            // Allow one new branch per row. Pay for collection, the snapshot, and all child sweeps.
            Stage::Replan => (rows + edges + rows, 2 * rows + edges + rows),
            Stage::Train => (rows, 0),
            Stage::Plan => (rows + edges, if self.model.is_none() { edges } else { 0 }),
        }
    }

    fn quote(&self, job: Job, scans: u64) -> u64 {
        let (per_sweep, prepare) = self.price(job.stage);
        scans + prepare + job.sweeps as u64 * per_sweep + 2 * self.rows as u64 + SCREEN
    }

    // Match the cost of a full review. More model outcomes buy fewer sweeps.
    fn size(&self, job: Job, rule: Schedule) -> Job {
        if rule.balanced() {
            let (unit, setup) = self.price(job.stage);
            Job {
                sweeps: (SCREEN.saturating_sub(setup) / unit).max(1) as usize,
                ..job
            }
        } else {
            job
        }
    }

    fn work(&mut self, task: &impl Grid, job: Job, scans: u64) -> Result<(f64, f64)> {
        self.bill.decisions += 1;
        self.bill.scans += scans;
        let old = self.learner.clone();
        if job.stage == Stage::Replan {
            self.collect()?;
        }
        for _ in 0..job.sweeps {
            match job.stage {
                Stage::Collect => self.collect()?,
                Stage::Train => self.train()?,
                Stage::Plan | Stage::Replan => self.plan()?,
            }
        }
        self.bill.checks += 2 * self.rows as u64;
        if common::actions(&self.views, &old)? == common::actions(&self.views, &self.learner)? {
            return Ok((0., 0.));
        }
        self.review(task, &old)
    }

    fn review(&mut self, task: &impl Grid, old: &Table) -> Result<(f64, f64)> {
        // A learner may trail the selection after an earlier rejection.
        // Charge the job only for the change from its own starting point.
        let mut marginal = 0.;
        let mut relative = 0.;
        for start in EpisodeStart::sequence(self.validate.next_u64()).take(PROBES) {
            // Simulate the common prefix once. Keep charging both logical paths so sharing changes no job selection or refund.
            let [a, b] = common::paired(task, &self.selected, &self.learner, &start)?.episodes;
            // The initial copy or last acceptance matched both policies. Skipped reviews preserve that match.
            let c = if self.reuse && self.selected_current {
                self.bill.saved += a.steps as u64;
                a
            } else {
                let row = rollout(task, old, &start)?;
                self.bill.reviews += row.steps as u64;
                row
            };
            relative += score(task, &b) - score(task, &a);
            marginal += score(task, &b) - score(task, &c);
            self.bill.reviews += (a.steps + b.steps) as u64;
        }
        // After a rejection equality is unknown, even on a tied score.
        self.selected_current = relative > 0.;
        if self.selected_current {
            self.selected.clone_from(&self.learner);
        }
        Ok((marginal / PROBES as f64, relative / PROBES as f64))
    }

    fn schedule(&mut self, task: &impl Grid, rule: Schedule, budget: u64) -> Result<u64> {
        self.reuse = matches!(rule, Schedule::Reuse | Schedule::FixedReuse);
        // The longer interval approximates the geometric midpoint between one replay sweep and a full review.
        let long = (SCREEN as usize / self.rows).isqrt().max(2);
        let mut jobs = Vec::new();
        let fresh = if matches!(rule, Schedule::Linked | Schedule::FixedLinked) {
            Stage::Replan
        } else {
            Stage::Collect
        };
        for stage in [fresh, Stage::Train, Stage::Plan] {
            for sweeps in [1, long] {
                jobs.push(Job { stage, sweeps });
                if rule.balanced() {
                    break;
                }
            }
        }
        if !matches!(
            rule,
            Schedule::Adaptive
                | Schedule::Relative
                | Schedule::Linked
                | Schedule::Balanced
                | Schedule::ZeroGain
                | Schedule::Reuse
        ) {
            // The fixed competitors ignore gains and pay one scan per admitted job.
            jobs.retain(|job| match rule {
                Schedule::Replay => job.stage == Stage::Train && job.sweeps == long,
                Schedule::Model => job.stage == Stage::Plan && job.sweeps == long,
                Schedule::Refresh => job.stage != Stage::Train,
                _ => true,
            });
            let mut left = budget;
            loop {
                let start = left;
                for &job in &jobs {
                    let job = self.size(job, rule);
                    let cost = NonZeroU64::new(self.quote(job, 1)).ok_or("empty quote")?;
                    if let Some(paid) = Reservation::charge(&mut left, cost) {
                        let before = self.bill.cost();
                        self.work(task, job, 1)?;
                        let used =
                            NonZeroU64::new(self.bill.cost() - before).ok_or("uncharged job")?;
                        paid.settle(used).ok_or("job exceeded its quote")?;
                    }
                }
                if start == left {
                    return Ok(left);
                }
            }
        }
        let scans = jobs.len() as u64;
        let mut root = WorkRoot::new(jobs, budget);
        while let Some(paid) =
            root.allocate(|job| NonZeroU64::new(self.quote(self.size(*job, rule), scans)))
        {
            let start = self.bill.cost();
            let job = self.size(*paid.action(), rule);
            let (marginal, relative) = self.work(task, job, scans)?;
            let used = NonZeroU64::new(self.bill.cost() - start).ok_or("uncharged job")?;
            paid.settle(used, rule.feedback(marginal, relative))?;
        }
        Ok(root.remaining())
    }
}

#[derive(Debug, PartialEq)]
struct Report {
    success: f64,
    reward: f64,
    promoted: bool,
    unspent: u64,
    bill: Ledger,
    confirmation: usize,
    confirm_steps: usize,
}

fn compare(task: &impl Grid, rule: Schedule, seed: u64) -> Result<Report> {
    let mut rng = Rng::new(seed);
    let confirm = rng.next_u64();
    let holdout = rng.next_u64();
    let mut study = Study::new(task.dynamics()?, &mut rng)?;
    let baseline = study.learner.clone();
    let unspent = study.schedule(task, rule, BUDGET - study.bill.cost())?;
    if study.bill.cost() + unspent != BUDGET {
        return Err("schedule ledger mismatch".into());
    }
    // Only the final frozen choice challenges the common one-sweep fallback.
    let mut confirm_steps = 0;
    let race = PairedGate::new(0.0..=1.0, 0.05)?
        .race(
            [&baseline, &study.selected],
            confirm,
            PAIRS.try_into()?,
            |model, start| {
                let row = rollout(task, model, start)?;
                confirm_steps += row.steps;
                Ok::<_, Box<dyn std::error::Error>>(score(task, &row))
            },
        )
        .map_err(|e| format!("{e}"))?;
    let (success, reward) = test(task, race.choice, holdout)?;
    Ok(Report {
        success,
        reward,
        promoted: race.index == 1,
        unspent,
        bill: study.bill,
        confirmation: race.episodes.into_iter().sum(),
        confirm_steps,
    })
}

fn evaluate(task: impl Grid, name: &str, seed: u64, rules: &[Schedule]) -> Result<()> {
    for &rule in rules {
        let r = compare(&task, rule, seed)?;
        let b = r.bill;
        let audit = if rules == REUSE {
            format!(",{}", b.saved)
        } else {
            String::new()
        };
        println!(
            "{name},{seed},{rule:?},{},{},{},{},{},{},{},{},{},{},{},{},{}{audit}",
            r.success,
            r.reward,
            usize::from(r.promoted),
            b.real,
            b.updates,
            b.outcomes,
            b.reviews,
            b.checks,
            b.scans,
            b.decisions,
            r.unspent,
            r.confirmation,
            r.confirm_steps
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let (seeds, rules) = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => (0..16, ORIGINAL),
        [flag] if flag == "--held-out" => (20_000..20_064, ORIGINAL),
        [flag] if flag == "--feedback" => (30_000..30_064, FEEDBACK),
        [flag] if flag == "--reuse" => (40_000..40_064, REUSE),
        _ => return Err("expected --held-out, --feedback, --reuse or no arguments".into()),
    };
    let audit = if rules == REUSE { ",saved_steps" } else { "" };
    println!(
        "task,seed,schedule,success,reward,promoted,environment,updates,outcomes,reviews,checks,scans,jobs,unspent,confirmation,confirm_steps{audit}"
    );
    for seed in seeds {
        evaluate(FrozenLake::dry(), "dry", seed, rules)?;
        evaluate(FrozenLake::default(), "ice", seed, rules)?;
        evaluate(CliffWalking::default(), "cliff", seed, rules)?;
        evaluate(CliffWalking::slippery(), "slippery", seed, rules)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "computation/tests.rs"]
mod tests;
