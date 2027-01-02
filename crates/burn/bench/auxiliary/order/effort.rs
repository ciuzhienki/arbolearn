//! Separate the ceilings on paths and new model transitions.
//! See crates/bench/compare/representation/auxiliary/effort/protocol.md.
use super::*;
use arbolearn::{rl::planning::InferenceCounts, search::StopReason};

#[path = "forest.rs"]
mod forest;

const SHORT: u32 = 32;
const LONG: u32 = 128;

#[derive(Default)]
struct Accounting {
    roots: usize,
    visits: u64,
    predictions: usize,
    limited: usize,
    asymmetric: usize,
    interrupted_asymmetric: usize,
    ties: usize,
    interrupted_ties: usize,
}

impl Accounting {
    fn observe(
        &mut self,
        tree: ModelOutcome<'_, usize, f64>,
        width: usize,
        budget: u32,
        cap: Option<u32>,
    ) -> Result<Evidence> {
        let (completed, added) = tree.visits();
        let cost = tree.node_count().checked_sub(1).ok_or("no root")?;
        if completed != added
            || completed > u64::from(budget)
            || cost as u64 > completed
            || cap.is_some_and(|n| cost > n as usize)
        {
            return Err("invalid search accounting".into());
        }
        let limited = match tree.stop_reason() {
            Some(StopReason::Budget) if completed == u64::from(budget) => false,
            Some(StopReason::NodeLimit)
                if cap == Some(cost as u32) && completed < u64::from(budget) =>
            {
                true
            }
            _ => return Err("unexpected search stop".into()),
        };
        let row = Evidence::new(tree, false, width, completed as u32)?;
        let asymmetric = row.visits.array_windows().any(|[a, b]| a != b);
        self.roots += 1;
        self.predictions += cost;
        self.visits += completed;
        self.limited += usize::from(limited);
        self.asymmetric += usize::from(asymmetric);
        self.interrupted_asymmetric += usize::from(limited && asymmetric);
        self.ties += usize::from(row.top.tied());
        self.interrupted_ties += usize::from(limited && row.top.tied());
        Ok(row)
    }

    fn report(&self, calls: InferenceCounts, n: usize) -> Result<Value> {
        if self.roots != n || n != calls.initial_rows || self.predictions != calls.recurrent_rows {
            return Err("inference counts disagree with searched trees".into());
        }
        Ok(json!({
            "work":teacher::work(calls),"visits":self.visits,"limited":self.limited,
            "asymmetric":self.asymmetric,"interrupted_asymmetric":self.interrupted_asymmetric,
            "ties":self.ties,"interrupted_ties":self.interrupted_ties
        }))
    }
}

// The model has no calibrated tail in this experiment. Each predicted edge owns one distinct child, including terminals and cutoff states.
fn planner(
    task: Task,
    visits: u32,
    shuffle: bool,
) -> Result<Planner<Measured<impl Model<State, usize, Utility = f64>>, usize>> {
    let mut planner = Mode::Base.planner(task, Tail::new(0.), visits, false)?;
    planner.config.shuffle_equal_priors = shuffle;
    Ok(planner)
}

impl<E: Control> Block<E> {
    fn deployment(
        &self,
        visits: u32,
        cap: Option<u32>,
        shuffle: bool,
        n: usize,
        lanes: usize,
    ) -> Result<Value> {
        let task = self.task;
        let mut planner = planner(task, visits, shuffle)?;
        planner.config.node_limit = cap.map(|x| x + 1);
        let mut audit = Accounting::default();
        let report = evaluate_batch_with(
            || {
                self.env
                    .clone()
                    .map_observation(move |f| task.menu(State::start(f)))
            },
            &mut planner
                .recurrent()
                .with_horizon(teacher::horizon())
                .with_review(|_, tree, proposal| {
                    let row = audit
                        .observe(tree.outcome(), task.width(), visits, cap)
                        .map_err(|e| {
                            eprintln!("{task:?} at {visits} cap {cap:?}: {e}");
                            PlanError::Model
                        })?;
                    if row.play != proposal.action {
                        return Err(PlanError::Model);
                    }
                    Ok(row.play)
                }),
            self.seed + 1,
            n,
            task.limit(),
            lanes,
            |_, _, _, _| {},
        )?;
        let steps = report.episodes().iter().map(|e| e.steps).sum();
        Ok(json!({
            "budget":visits,"cap":cap,"shuffle":shuffle,
            "audit":audit.report(planner.evaluator.counts(), steps)?,"score":score(&report)
        }))
    }

    pub(crate) fn effort(&self) -> Result<Value> {
        let sample = self
            .task
            .collect(self.env.clone(), self.seed + 2, DIAGNOSTIC)?;
        let fixed = matched(self.task, &sample, self.seed + 3)?;
        let mut arms = Vec::new();
        for (visits, cap) in [(SHORT, None), (LONG, Some(SHORT)), (LONG, None)] {
            for shuffle in [false, true] {
                arms.push(self.deployment(visits, cap, shuffle, STARTS, BATCH)?);
            }
        }
        Ok(json!({
            "task":format!("{:?}",self.task),"seed":self.seed,
            "diagnostic":sample.len(),"fixed":fixed,"arms":arms
        }))
    }
}

struct Panel {
    decisions: Vec<(u32, Evidence)>,
    audit: Value,
}

fn inspect(
    task: Task,
    sample: &[Row],
    seed: u64,
    shuffle: bool,
    limits: Option<&[u32]>,
) -> Result<Panel> {
    let mut rng = Rng::new(seed);
    let mut planner = planner(task, LONG, shuffle)?;
    let mut audit = Accounting::default();
    let mut decisions = Vec::with_capacity(sample.len());
    for (idx, row) in sample.iter().enumerate() {
        let cap = limits
            .map(|v| v.get(idx).copied().ok_or("missing paired limit"))
            .transpose()?;
        planner.config.node_limit = cap.map(|v| v + 1);
        let input = task.menu(State::start(row.observation));
        let before = audit.predictions;
        let result = planner
            .recurrent()
            .with_horizon(teacher::horizon())
            .inspect([(rng.next_u64(), &input)], |_, tree| {
                audit.observe(tree, task.width(), LONG, cap)
            })?
            .pop()
            .ok_or("missing diagnostic decision")??;
        let spent = u32::try_from(audit.predictions - before)?;
        if cap.is_some_and(|n| n != spent) {
            return Err("unequal transition count on a matched root".into());
        }
        decisions.push((spent, result));
    }
    Ok(Panel {
        decisions,
        audit: audit.report(planner.evaluator.counts(), sample.len())?,
    })
}

fn contrast(left: &Panel, right: &Panel) -> Value {
    let mut comparison = Comparison::default();
    let (mut fewer, mut more) = (0, 0);
    for ((l, a), (r, b)) in left.decisions.iter().zip(&right.decisions) {
        comparison.add(a, b);
        fewer += usize::from(l > r);
        more += usize::from(l < r);
    }
    json!({
        "stable":left.audit,"shuffle":right.audit,"compare":comparison.report(),
        "fewer":fewer,"more":more
    })
}

fn matched(task: Task, sample: &[Row], seed: u64) -> Result<Value> {
    let a = inspect(task, sample, seed, false, None)?;
    let b = inspect(task, sample, seed, true, None)?;
    let limits = a
        .decisions
        .iter()
        .zip(&b.decisions)
        .map(|((l, _), (r, _))| (*l).min(*r))
        .collect::<Vec<_>>();
    let x = inspect(task, sample, seed, false, Some(&limits))?;
    let y = inspect(task, sample, seed, true, Some(&limits))?;
    let mut changes = Vec::new();
    for (full, capped) in [(&a, &x), (&b, &y)] {
        let mut changed = 0;
        for ((n, old), (m, new)) in full.decisions.iter().zip(&capped.decisions) {
            if n == m && old != new {
                return Err("nonbinding cap changed diagnostic evidence".into());
            }
            changed += usize::from(old.play != new.play);
        }
        changes.push(changed);
    }
    Ok(json!({
        "full":contrast(&a,&b),"matched":contrast(&x,&y),"changes":changes
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_without_a_cap_is_the_existing_control() -> Result<()> {
        let block = Block {
            task: Task::Cart,
            env: cart(),
            seed: 618,
        };
        let tested = block.deployment(8, None, false, 3, 3)?;
        let control = block.ordered(Arm::Base, 8, Tail::new(0.), 3, 3)?;
        assert_eq!(tested["score"], control["score"]);
        assert_eq!(tested["audit"]["work"], control["work"]);
        Ok(())
    }

    #[test]
    fn the_same_cap_applies_to_every_lane() -> Result<()> {
        let block = Block {
            task: Task::Pendulum,
            env: swing(),
            seed: 173,
        };
        let run = |lanes| block.deployment(16, Some(7), true, 3, lanes);
        let serial = run(1)?;
        let batch = run(3)?;
        assert_eq!(serial["score"], batch["score"]);
        for result in [&serial, &batch] {
            assert_eq!(result["audit"]["limited"], 600);
            assert_eq!(result["audit"]["visits"], 4200);
            assert_eq!(result["audit"]["work"]["transitions"], 4200);
        }
        Ok(())
    }

    #[test]
    fn fixed_roots_buy_identical_recurrent_rows() -> Result<()> {
        let rows = Task::Cart.collect(cart(), 229, 32)?;
        let data = matched(Task::Cart, &rows, 541)?;
        let paired = &data["matched"];
        assert_eq!(paired["fewer"], 0);
        assert_eq!(paired["more"], 0);
        assert_eq!(
            paired["stable"]["work"]["transitions"],
            paired["shuffle"]["work"]["transitions"]
        );
        Ok(())
    }
}
