//! Score the same legal menu by network and depth-one backup.
use super::{Actor, Result, TEST, Task, View};
use arbolearn::rl::{
    BatchInput, BatchPolicy, Decision, Env, Report,
    control::{Scorer, Scores, ValuePolicy},
    evaluate_batch, evaluate_batch_with,
    planning::{Deterministic, Model, OneStep, PriorScope, ScoreUse, Scored},
    select_by_return,
};
use arbolearn::root::Rule;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
const VALID: usize = 32;
const BATCH: usize = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Path {
    roots: usize,
    edges: usize,
    leaves: usize,
    first: Option<(usize, usize, usize, f64, f64, bool, bool)>,
    changes: usize,
    terminal_changes: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Control,
    Once,
    Full,
    Shadow,
}

struct Reader<'a, M> {
    actor: Actor,
    model: &'a mut M,
    simulated: &'a RefCell<Vec<bool>>,
    inferred: &'a Cell<usize>,
    lanes: [Path; BATCH],
    mode: Mode,
}

fn advantage(scores: &Scores<usize>, a: usize, b: usize) -> Result<f64> {
    let q = |key| {
        scores
            .values
            .iter()
            .find(|x| x.0 == key)
            .map(|x| x.1)
            .ok_or("action absent")
    };
    Ok(q(a)? - q(b)?)
}

impl<const I: usize, M: Model<[f32; I], usize, Utility = f64>> BatchPolicy<View<I>>
    for Reader<'_, M>
{
    type Action = usize;
    type Info = Path;
    type Error = Box<dyn std::error::Error>;

    fn act_batch(
        &mut self,
        batch: &mut [BatchInput<View<I>>],
    ) -> Result<Vec<Decision<usize, Path>>> {
        let mut active = Vec::new();
        for input in batch.iter() {
            let path = self.lanes.get_mut(input.lane()).ok_or("lane")?;
            if input.first() {
                *path = Path::default();
            }
            if path.first.is_none() || matches!(self.mode, Mode::Full | Mode::Shadow) {
                active.push(input.observation());
            }
        }
        self.simulated.borrow_mut().clear();
        self.inferred.set(0);
        let mut plans = OneStep::new(self.model).values(&active)?.into_iter();
        let simulated = self.simulated.borrow();
        if simulated.iter().filter(|&&live| live).count() != self.inferred.get() {
            return Err("leaf count mismatch".into());
        }
        let views = batch
            .iter()
            .map(BatchInput::observation)
            .collect::<Vec<_>>();
        let direct = self.actor.scores(&views)?;
        let mut replies = Vec::new();
        let mut edges = simulated.as_slice();
        for (input, scores) in batch.iter().zip(direct) {
            let path = self.lanes.get_mut(input.lane()).ok_or("lane")?;
            let a = scores.greedy().ok_or("direct choice")?;
            let mut action = a;
            if path.first.is_none() || matches!(self.mode, Mode::Full | Mode::Shadow) {
                let plan = plans.next().ok_or("no expansion")?;
                let b = plan.greedy().ok_or("depth-one choice")?;
                let legal = &input.observation().actions;
                let (row, remaining) = edges.split_at_checked(legal.len()).ok_or("short batch")?;
                edges = remaining;
                path.edges += row.len();
                path.leaves += row.iter().filter(|&&live| live).count();
                if b != a {
                    let terminal = |x| {
                        legal
                            .iter()
                            .position(|&k| x == k)
                            .and_then(|j| row.get(j))
                            .map(|&live| !live)
                            .ok_or("missing edge")
                    };
                    let first = (
                        path.roots,
                        a,
                        b,
                        advantage(&scores, a, b)?,
                        advantage(&plan, b, a)?,
                        terminal(a)?,
                        terminal(b)?,
                    );
                    path.first.get_or_insert(first);
                    path.changes += 1;
                    path.terminal_changes += usize::from(first.6 && !first.5);
                    if matches!(self.mode, Mode::Once | Mode::Full) {
                        action = b;
                    }
                }
            }
            path.roots += 1;
            replies.push(Decision {
                action,
                info: *path,
            });
        }
        if !edges.is_empty() || plans.next().is_some() || replies.len() != batch.len() {
            return Err("misaligned branches".into());
        }
        Ok(replies)
    }
}

struct Outcomes {
    report: Report,
    paths: Vec<Path>,
    good: Vec<bool>,
    boundaries: [usize; 5],
}

impl Path {
    fn event(&self) -> Option<(usize, usize, usize, bool, bool)> {
        self.first.map(|(t, a, b, _, _, u, v)| (t, a, b, u, v))
    }
    fn same_stats(&self, other: &Self) -> bool {
        self.event() == other.event()
            && Self {
                first: None,
                ..*self
            } == Self {
                first: None,
                ..*other
            }
    }
}

fn render(all: &[Outcomes]) -> Result<(Value, Vec<Value>)> {
    let mut drift = Vec::new();
    let [control, _, _, shadow] = all else {
        return Err("absent comparison".into());
    };
    if shadow.report != control.report || shadow.good != control.good {
        return Err("shadow action drift".into());
    }
    let mut records = Vec::new();
    for i in 0..TEST {
        let changes = all
            .iter()
            .map(|x| x.paths.get(i).ok_or("bad trial"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let [a, b, c, d] = changes.as_slice() else {
            return Err("bad arms".into());
        };
        if a.event() != b.event()
            || a.event() != c.event()
            || a.event() != d.event()
            || (a.edges, a.leaves) != (b.edges, b.leaves)
        {
            return Err(format!("first discrepancy or budget differs at {i} {changes:?}").into());
        }
        if changes.iter().any(|p| p.first != a.first) {
            drift.push(json!([
                i,
                changes.iter().map(|p| p.first).collect::<Vec<_>>()
            ]));
        }
        let mut outcomes = Vec::new();
        for (arm, trace) in all.iter().zip(changes) {
            let ep = arm.report.episodes().get(i).ok_or("absent episode")?;
            if ep.steps != trace.roots {
                return Err("wrong length".into());
            }
            outcomes.push(json!([
                ep.reward,
                arm.good.get(i),
                trace.roots,
                trace.edges,
                trace.leaves,
                trace.changes,
                trace.terminal_changes
            ]));
        }
        records.push(json!([
            control.paths.get(i).ok_or("absent trace")?.first,
            outcomes
        ]));
    }
    Ok((json!(records), drift))
}

pub(super) fn run<E, const I: usize>(
    spec: &Task<E, I>,
    mut actor: Actor,
    panel: &str,
    i: u64,
    seed: u64,
    test: u64,
) -> Result<()>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let Task {
        name: task,
        limit,
        gamma,
        success,
        motion,
        boundary,
        ..
    } = *spec;
    let simulated = RefCell::new(Vec::new());
    let inferred = Cell::new(0usize);
    let step = |state: &[f32; I], action: usize| {
        let next = motion(state, action)?;
        simulated
            .borrow_mut()
            .push(next.backup(gamma).discount != 0.);
        Ok::<_, &'static str>(next)
    };
    let mut source = actor.clone();
    let estimate = ValuePolicy::new(
        |observations: &[&View<I>]| {
            inferred.set(inferred.get() + observations.len());
            source.scores(observations)
        },
        Rule::GREEDY,
    );
    let mut model = Scored::new(
        Deterministic::new(gamma, step, |_| 0.)?,
        estimate,
        ScoreUse::Value,
    );
    model.scope = PriorScope::Interior;
    let valid = [
        evaluate_batch(E::default, &mut actor, test + 1009, VALID, limit, BATCH)?,
        evaluate_batch(
            E::default,
            &mut OneStep::new(&mut model),
            test + 1009,
            VALID,
            limit,
            BATCH,
        )?,
    ];
    let pick = select_by_return(0..2, |&k| valid.get(k).cloned().ok_or("missing report"))?.choice;
    let val = valid.each_ref().map(|r| {
        (
            r.mean_reward(),
            r.episodes().iter().map(|x| x.steps).sum::<usize>(),
        )
    });
    let charge = (simulated.borrow().len(), inferred.get());
    if simulated.borrow().iter().filter(|&&x| x).count() != charge.1 {
        return Err("validation budget".into());
    }
    let mut execute = |width| -> Result<Vec<Outcomes>> {
        let mut outcomes = Vec::new();
        for mode in [Mode::Control, Mode::Once, Mode::Full, Mode::Shadow] {
            let mut reader = Reader {
                actor: actor.clone(),
                model: &mut model,
                simulated: &simulated,
                inferred: &inferred,
                lanes: [Path::default(); BATCH],
                mode,
            };
            let mut paths = vec![Path::default(); TEST];
            let mut good = vec![false; TEST];
            let mut boundaries = [0; 5];
            let report = evaluate_batch_with(
                E::default,
                &mut reader,
                test,
                TEST,
                limit,
                width,
                |n, env, ep, row| {
                    if let Some(classify) = boundary
                        && let Some(slot) = boundaries.get_mut(classify(ep, &row.next.observation))
                    {
                        *slot += 1;
                    }
                    if let Some(path) = paths.get_mut(n) {
                        *path = row.info;
                    }
                    if let Some(ok) = good.get_mut(n) {
                        *ok = success(env, ep);
                    }
                },
            )?;
            outcomes.push(Outcomes {
                report,
                paths,
                good,
                boundaries,
            });
        }
        Ok(outcomes)
    };
    let outcomes = execute(BATCH)?;
    let (trials, drift) = render(&outcomes)?;
    let mut record = json!({"task":task,"panel":panel,"i":i,"seed":seed,"test":test,"valid":val,"charge":charge,"pick":pick,"trials":trials});
    if !drift.is_empty() {
        let check = execute(1)?;
        if !render(&check)?.1.is_empty() {
            return Err("scalar prefix scores differ".into());
        }
        for (x, y) in outcomes.iter().zip(&check) {
            if x.report != y.report
                || x.boundaries != y.boundaries
                || x.good != y.good
                || !x.paths.iter().zip(&y.paths).all(|(a, b)| a.same_stats(b))
            {
                return Err("scalar and batched decisions differ".into());
            }
        }
        record["scalar_audit"] = json!(drift);
    }
    if let Some(review) = spec.review
        && let [a, b, c, _] = outcomes.as_slice()
    {
        review(&actor, seed, test, [&a.report, &b.report, &c.report])?;
    }
    if boundary.is_some() {
        let counts = outcomes.iter().map(|o| o.boundaries).collect::<Vec<_>>();
        let ends = json!({"panel":panel,"i":i,"seed":seed,"counts":counts});
        println!("\nBOUNDARY {ends}");
    }
    println!("\nSTEP {record}");
    Ok(())
}
