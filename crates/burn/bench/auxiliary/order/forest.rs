//! Split visits between trees with matched, independent, or reversed action orders.
//! See crates/bench/compare/representation/auxiliary/forest/protocol.md.
use super::*;
use arbolearn::{
    rl::{BatchInput, BatchPolicy},
    root::{Branch, Pooling, ranked_argmax},
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Single,
    Repeat,
    Fresh,
    Reverse,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Readout {
    Visits,
    Value,
}

// Draw three keys per decision even when there is only one tree, no ties, or a shorter batch.
struct Draw {
    frame: Frame,
    first: u64,
    partner: u64,
    priority: Vec<usize>,
}

impl Draw {
    fn new(task: Task, frame: Frame, rng: &mut Rng) -> Self {
        let first = rng.next_u64();
        let partner = rng.next_u64();
        let mut priority: Vec<_> = (0..task.width()).collect();
        Rng::new(rng.next_u64()).shuffle(&mut priority);
        Self {
            frame,
            first,
            partner,
            priority,
        }
    }

    fn root(&self, task: Task, stream: Layout) -> Discrete<State, usize> {
        let seed = if stream == Layout::Fresh {
            self.partner
        } else {
            self.first
        };
        let mut root = Arm::Shuffle.observation(task, self.frame, seed);
        if stream == Layout::Reverse {
            root.actions.reverse();
        }
        root
    }
}

#[derive(Debug, PartialEq)]
struct Record {
    row: Evidence,
    predictions: u32,
}

impl Record {
    fn snapshot(&self) -> Value {
        let row = &self.row;
        json!({"play":row.play,"q":row.q,"visits":row.visits,"predictions":self.predictions})
    }

    fn branches(&self) -> impl Iterator<Item = Branch<usize>> + '_ {
        self.row
            .q
            .iter()
            .zip(&self.row.visits)
            .enumerate()
            .map(|(action, (&value, &visits))| Branch {
                action,
                value,
                visits,
            })
    }
}

struct Tree<M> {
    task: Task,
    visits: u32,
    stream: Layout,
    planner: Planner<Measured<M>, usize>,
}

fn tree(
    task: Task,
    visits: u32,
    stream: Layout,
) -> Result<Tree<impl Model<State, usize, Utility = f64>>> {
    let planner = Mode::Base.planner(task, Tail::new(0.), visits, stream == Layout::Reverse)?;
    Ok(Tree {
        task,
        visits,
        stream,
        planner,
    })
}

impl<M: Model<State, usize, Utility = f64>> Tree<M> {
    fn search(
        &mut self,
        draws: &[Draw],
        cap: Option<u32>,
        audit: &mut Accounting,
    ) -> Result<Vec<Record>> {
        let roots: Vec<_> = draws
            .iter()
            .map(|d| d.root(self.task, self.stream))
            .collect();
        self.planner.config.node_limit = cap.map(|n| n + 1);
        self.planner
            .recurrent()
            .with_horizon(teacher::horizon())
            .inspect(roots.iter().map(|r| (r.state.ticket, r)), |_, outcome| {
                let before = audit.predictions;
                let row = audit.observe(outcome, self.task.width(), self.visits, cap)?;
                Ok(Record {
                    row,
                    predictions: u32::try_from(audit.predictions - before)?,
                })
            })?
            .into_iter()
            .collect()
    }
}

fn counts<'a, M: 'a>(plans: impl IntoIterator<Item = &'a Tree<M>>) -> InferenceCounts {
    let mut sum = InferenceCounts::default();
    for plan in plans {
        let c = plan.planner.evaluator.counts();
        sum.initial_rows += c.initial_rows;
        sum.recurrent_rows += c.recurrent_rows;
        sum.initial_batches += c.initial_batches;
        sum.recurrent_batches += c.recurrent_batches;
    }
    sum
}

fn pooled(first: &Record, partner: Option<&Record>) -> Result<Vec<Branch<usize>>> {
    if let Some(other) = partner {
        let slots = first.branches().chain(other.branches()).collect();
        Ok(Branch::pooled_by(slots, Pooling::Merge, |a| *a)?)
    } else {
        Ok(first.branches().collect())
    }
}

fn choices(actions: &[Branch<usize>], priority: &[usize]) -> Result<(usize, usize)> {
    // Evidence enumerates physical IDs. Merge retains their first-seen order.
    if actions.len() != priority.len() {
        return Err("incomplete pooled menu".into());
    }
    let most = actions.iter().map(|a| a.visits).max().ok_or("no visits")?;
    let pick = |minimum| {
        ranked_argmax(
            actions
                .iter()
                .zip(priority)
                .filter(|(a, _)| a.visits >= minimum)
                .map(|(a, &rank)| ((rank, a.action), a.value, a.value)),
        )
        .map(|((_, action), _)| action)
    };
    Ok((pick(most)?, pick(0)?))
}

struct Forest<M> {
    first: Tree<M>,
    partner: Option<Tree<M>>,
    readout: Readout,
    cap: Option<u32>,
    audit: Accounting,
    replaced: usize,
    disagree: usize,
}

impl<M: Model<State, usize, Utility = f64>> Forest<M> {
    fn run(
        &mut self,
        draws: &[Draw],
        mut review: impl FnMut(&Draw, &[Branch<usize>], usize, u32, (usize, usize)),
    ) -> Result<Vec<Decision<usize>>> {
        let first = self.first.search(draws, self.cap, &mut self.audit)?;
        let partner = self
            .partner
            .as_mut()
            .map(|p| p.search(draws, self.cap, &mut self.audit))
            .transpose()?;
        if self
            .partner
            .as_ref()
            .is_some_and(|p| p.stream == Layout::Repeat)
            && partner.as_ref() != Some(&first)
        {
            return Err("a repeated tree changed the evidence".into());
        }
        draws
            .iter()
            .zip(first)
            .enumerate()
            .map(|(i, (d, row))| {
                let other = partner
                    .as_ref()
                    .map(|v| v.get(i).ok_or("unpaired tree"))
                    .transpose()?;
                let actions = pooled(&row, other)?;
                let (visits, value) = choices(&actions, &d.priority)?;
                let predictions = row.predictions + other.map_or(0, |r| r.predictions);
                review(d, &actions, row.row.play, predictions, (visits, value));
                self.disagree += usize::from(visits != value);
                let action = if self.readout == Readout::Visits {
                    visits
                } else {
                    value
                };
                self.replaced += usize::from(action != row.row.play);
                Ok(Decision::new(action))
            })
            .collect()
    }
}

impl<M: Model<State, usize, Utility = f64>> BatchPolicy<Frame> for Forest<M> {
    type Action = usize;
    type Info = ();
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Frame>],
    ) -> std::result::Result<Vec<Decision<usize>>, PlanError> {
        let draws: Vec<_> = inputs
            .iter_mut()
            .map(|o| {
                let (frame, rng) = o.parts();
                Draw::new(self.first.task, *frame, rng)
            })
            .collect();
        self.run(&draws, |_, _, _, _, _| {}).map_err(|error| {
            eprintln!("forest: {error}");
            PlanError::Model
        })
    }
}

#[path = "forest/packets.rs"]
mod packets;

fn policy(
    task: Task,
    arm: Layout,
    readout: Readout,
    cap: Option<u32>,
) -> Result<Forest<impl Model<State, usize, Utility = f64>>> {
    let trees = if arm == Layout::Single { 1 } else { 2 };
    let visits = LONG / trees;
    Ok(Forest {
        first: tree(task, visits, Layout::Single)?,
        partner: (trees == 2).then(|| tree(task, visits, arm)).transpose()?,
        readout,
        cap: cap.map(|c| c / trees),
        audit: Accounting::default(),
        replaced: 0,
        disagree: 0,
    })
}

impl<E: Control> Block<E> {
    fn split_budget(
        &self,
        arm: Layout,
        readout: Readout,
        cap: Option<u32>,
        n: usize,
        lanes: usize,
    ) -> Result<Value> {
        self.play_forest(
            &format!("{arm:?}"),
            policy(self.task, arm, readout, cap)?,
            n,
            lanes,
        )
    }

    fn play_forest<M: Model<State, usize, Utility = f64>>(
        &self,
        name: &str,
        mut policy: Forest<M>,
        n: usize,
        lanes: usize,
    ) -> Result<Value> {
        let readout = policy.readout;
        let trees = 1 + u32::from(policy.partner.is_some());
        let cap = policy.cap.map(|n| n * trees);
        let report = evaluate_batch(
            || self.env.clone(),
            &mut policy,
            self.seed + 1,
            n,
            self.task.limit(),
            lanes,
        )?;
        let steps: usize = report.episodes().iter().map(|e| e.steps).sum();
        let calls = counts(std::iter::once(&policy.first).chain(&policy.partner));
        Ok(json!({
            "arm":name,"readout":format!("{readout:?}"),"cap":cap,
            "score":score(&report),"replaced":policy.replaced,"disagree":policy.disagree,
            "audit":policy.audit.report(calls, steps * trees as usize)?
        }))
    }

    pub(crate) fn forest(&self) -> Result<Value> {
        let sample = self
            .task
            .collect(self.env.clone(), self.seed + 2, DIAGNOSTIC)?;
        let (fixed, noise) = diagnose(
            self.task,
            sample.get(..128).ok_or("too few fixed roots")?,
            self.seed + 3,
        )?;
        let mut arms = Vec::new();
        for cap in [None, Some(SHORT)] {
            for arm in [
                Layout::Single,
                Layout::Repeat,
                Layout::Fresh,
                Layout::Reverse,
            ] {
                for readout in [Readout::Visits, Readout::Value] {
                    arms.push(self.split_budget(arm, readout, cap, STARTS, BATCH)?);
                }
            }
        }
        Ok(
            json!({"task":format!("{:?}",self.task),"seed":self.seed,"diagnostic":sample.len(),"fixed":fixed,"noise":noise,"arms":arms}),
        )
    }
}

fn suite(task: Task, visits: u32) -> Result<[Tree<impl Model<State, usize, Utility = f64>>; 5]> {
    let half = visits / 2;
    Ok([
        tree(task, visits, Layout::Single)?,
        tree(task, half, Layout::Single)?,
        tree(task, half, Layout::Repeat)?,
        tree(task, half, Layout::Fresh)?,
        tree(task, half, Layout::Reverse)?,
    ])
}

fn point<M: Model<State, usize, Utility = f64>>(
    plans: &mut [Tree<M>; 5],
    draw: &Draw,
    audit: &mut Accounting,
    half_cap: Option<u32>,
) -> Result<[Record; 5]> {
    let mut records = Vec::with_capacity(5);
    for (i, plan) in plans.iter_mut().enumerate() {
        let cap = half_cap.map(|n| if i == 0 { n * 2 } else { n });
        let row = plan
            .search(std::slice::from_ref(draw), cap, audit)?
            .pop()
            .ok_or("missing fixed observation")?;
        if cap.is_some_and(|n| row.predictions != n) {
            return Err("unmatched prediction count".into());
        }
        records.push(row);
    }
    let records: [Record; 5] = records.try_into().map_err(|_| "incomplete tree panel")?;
    if records[1] != records[2] {
        return Err("a fixed repeated tree changed the evidence".into());
    }
    Ok(records)
}

fn snapshot(rows: &[Record]) -> Vec<Value> {
    rows.iter().map(Record::snapshot).collect()
}

fn diagnose(task: Task, sample: &[Row], seed: u64) -> Result<(Vec<Value>, Vec<Value>)> {
    let mut rng = Rng::new(seed);
    let mut plans = suite(task, LONG)?;
    let mut even = suite(task, 120)?;
    let mut audit = Accounting::default();
    let mut fixed = Vec::with_capacity(sample.len());
    let mut expected = 0;
    for row in sample {
        let draw = Draw::new(task, row.observation, &mut rng);
        let full = point(&mut plans, &draw, &mut audit, None)?;
        let balanced = point(&mut even, &draw, &mut audit, None)?;
        expected += 10;
        let limit = full
            .iter()
            .skip(1)
            .fold(full[0].predictions / 2, |n, r| n.min(r.predictions));
        let paired = if limit >= task.width() as u32 {
            let runs = point(&mut plans, &draw, &mut audit, Some(limit))?;
            expected += 5;
            for (a, b) in full.iter().zip(&runs) {
                if a.predictions == b.predictions && a != b {
                    return Err("equal prediction limits changed the evidence".into());
                }
            }
            Some(snapshot(&runs))
        } else {
            None
        };
        fixed.push(json!({"priority":draw.priority,"full":snapshot(&full),"even":snapshot(&balanced),"matched":paired}));
    }
    let mut noise = Vec::new();
    for row in sample.iter().take(32) {
        let draws: Vec<_> = (0..16)
            .map(|_| Draw::new(task, row.observation, &mut rng))
            .collect();
        let mut delta = vec![[0.; 3]; draws.len()];
        let [_, first, _, fresh, reverse] = &mut plans;
        for (col, plan) in [first, fresh, reverse].into_iter().enumerate() {
            let records = plan.search(&draws, None, &mut audit)?;
            for (slot, r) in delta.iter_mut().zip(records) {
                let q = &r.row.q;
                *slot.get_mut(col).ok_or("missing partner")? =
                    q.last().ok_or("empty menu")? - q.first().ok_or("empty menu")?;
            }
            expected += draws.len();
        }
        noise.push(json!(delta));
    }
    audit.report(counts(plans.iter().chain(&even)), expected)?;
    Ok((fixed, noise))
}

#[cfg(test)]
#[path = "forest/tests.rs"]
mod tests;
