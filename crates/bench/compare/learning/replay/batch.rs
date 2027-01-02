//! Compare the prefix and the entire search on the same fixed-width stream.
use super::{Actor, Result, Task, View};
use arbolearn::rl::{
    BatchInput, BatchPolicy, Decision, Env, Episode, Report,
    control::{Scorer, ValuePolicy},
    evaluate_batch, evaluate_batch_until,
    planning::{Deterministic, OneStep, PriorScope, ScoreUse, Scored},
    select_by_return,
};
use arbolearn::root::{BoundedReturns, Rule};
use serde_json::{Value, json};
use std::{cell::Cell, ops::ControlFlow, time::Instant};

#[path = "width.rs"]
pub(super) mod width;
const N: usize = 32;

#[derive(Default)]
struct Meter {
    model: Cell<usize>,
    neural: Cell<usize>,
}

#[derive(Default)]
struct Trace {
    started: usize,
    slots: [usize; N],
    actions: [Vec<usize>; N],
    turns: Vec<(usize, usize, usize)>,
}

struct Measured<'a, P> {
    meter: &'a Meter,
    trace: &'a mut Trace,
    inner: P,
}

impl<const I: usize, P> BatchPolicy<View<I>> for Measured<'_, P>
where
    P: BatchPolicy<View<I>, Action = usize>,
    P::Error: std::fmt::Debug,
{
    type Action = usize;
    type Info = P::Info;
    type Error = String;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View<I>>],
    ) -> std::result::Result<Vec<Decision<usize, P::Info>>, String> {
        let output = self.inner.act_batch(inputs).map_err(|e| format!("{e:?}"))?;
        for (input, d) in inputs.iter().zip(&output) {
            let slot = self
                .trace
                .slots
                .get_mut(input.lane())
                .ok_or("missing lane")?;
            if input.first() {
                *slot = self.trace.started;
                self.trace.started += 1;
            }
            self.trace
                .actions
                .get_mut(*slot)
                .ok_or("missing lane")?
                .push(d.action);
        }
        self.trace.turns.push((
            inputs.len(),
            self.meter.model.get(),
            self.meter.neural.get(),
        ));
        Ok(output)
    }
}

fn interval(task: &str) -> Result<(f64, f64)> {
    let slack = 2f64.powi(-20);
    match task {
        "cartpole" => Ok((8., 500.)),
        "braking" => Ok((-3.64 - slack, 2.2 + slack)),
        "dispatch" => Ok((-10., -1.)),
        _ => Err("unregistered task".into()),
    }
}

struct Review {
    rows: [BoundedReturns<'static>; 2],
    finished: Vec<(usize, Episode)>,
    widths: Vec<usize>,
}

impl Review {
    fn new(task: &str, direct: &Report) -> Result<Self> {
        let empty = BoundedReturns::uniform(N as u64, interval(task)?)?;
        let mut a = empty.clone();
        for episode in direct.episodes() {
            a.observe(episode.reward)?;
        }
        if a.mean_bounds() != (direct.mean_reward(), direct.mean_reward()) {
            return Err("different Direct bounds".into());
        }
        Ok(Self {
            rows: [a, empty],
            finished: Vec::new(),
            widths: Vec::new(),
        })
    }
    fn inspect(&mut self, rows: usize, done: &[(usize, Episode)]) -> ControlFlow<Result<usize>> {
        self.widths.push(rows);
        if done.is_empty() {
            return ControlFlow::Continue(());
        }
        let [_, search] = &mut self.rows;
        for (_, ep) in done {
            if let Err(e) = search.observe(ep.reward) {
                return ControlFlow::Break(Err(e.into()));
            }
        }
        self.finished.extend_from_slice(done);
        match BoundedReturns::settled_slot(&self.rows) {
            Some(i) => ControlFlow::Break(Ok(i)),
            None => ControlFlow::Continue(()),
        }
    }
    fn check(&self, full: &Report, trace: &Trace) -> Result<()> {
        let n = trace.turns.len();
        let observed = full
            .episodes()
            .iter()
            .enumerate()
            .filter(|(_, q)| q.steps <= n)
            .count();
        if observed != self.finished.len()
            || !self
                .widths
                .iter()
                .copied()
                .eq(trace.turns.iter().map(|x| x.0))
        {
            return Err("wrong callback count".into());
        }
        let mut expected = full
            .episodes()
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, ep)| ep.steps <= n)
            .collect::<Vec<_>>();
        expected.sort_by_key(|(_, ep)| ep.steps);
        if expected != self.finished {
            return Err("different completion stream".into());
        }
        Ok(())
    }
}

enum Trial {
    Full(Report),
    Stopped(usize, Box<Review>),
}

fn trial<E, const I: usize>(
    spec: &Task<E, I>,
    mut actor: Actor,
    trace: &mut Trace,
    seed: u64,
    direct: Option<&Report>,
    width: usize,
) -> Result<Trial>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let meter = Meter::default();
    let dynamics = |state: &[f32; I], action| {
        meter.model.set(meter.model.get() + 1);
        (spec.motion)(state, action)
    };
    let scoring = ValuePolicy::new(
        |views: &[&View<I>]| {
            meter.neural.set(meter.neural.get() + views.len());
            actor.scores(views)
        },
        Rule::GREEDY,
    );
    let mut model = Scored::new(
        Deterministic::new(spec.gamma, dynamics, |_| 0.)?,
        scoring,
        ScoreUse::Value,
    );
    model.scope = PriorScope::Interior;
    let mut policy = Measured {
        meter: &meter,
        trace,
        inner: OneStep::new(&mut model),
    };
    let Some(reference) = direct else {
        return Ok(Trial::Full(evaluate_batch(
            E::default,
            &mut policy,
            seed,
            N,
            spec.limit,
            width,
        )?));
    };
    let mut review = Review::new(spec.name, reference)?;
    let chosen = if let Some(slot) = BoundedReturns::settled_slot(&review.rows) {
        slot
    } else {
        match evaluate_batch_until(
            E::default,
            &mut policy,
            seed,
            N,
            spec.limit,
            width,
            |rows, done| review.inspect(rows, done),
        )? {
            ControlFlow::Continue(_) => return Err("no final certificate".into()),
            ControlFlow::Break(result) => result?,
        }
    };
    Ok(Trial::Stopped(chosen, Box::new(review)))
}

fn ledger(trace: &Trace, report: Option<&Report>) -> Result<Value> {
    let actions = trace
        .actions
        .iter()
        .map(|a| a.iter().map(usize::to_string).collect::<String>())
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    if let Some(full) = report {
        for (trial, path) in full.episodes().iter().zip(&actions) {
            if trial.steps != path.len() {
                return Err("action count mismatch".into());
            }
            rows.push(json!([
                trial.reward,
                trial.steps,
                format!("{:?}", trial.end)
            ]));
        }
    }
    Ok(json!({"actions":actions,"turns":trace.turns,"episodes":rows}))
}

pub(super) fn run<E, const I: usize>(
    spec: &Task<E, I>,
    actor: Actor,
    panel: &str,
    index: u64,
    seed: u64,
    test: u64,
) -> Result<()>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let start = test + 1009;
    let mut root = Trace::default();
    let mut all = Trace::default();
    let mut partial = Trace::default();
    let timer = Instant::now();
    let mut direct = Measured {
        meter: &Meter::default(),
        trace: &mut root,
        inner: actor.clone(),
    };
    let baseline = evaluate_batch(E::default, &mut direct, start, N, spec.limit, N)?;
    let direct_ns = timer.elapsed().as_nanos();
    let full_actor = actor.clone();
    let timer = Instant::now();
    let Trial::Full(reference) = trial(spec, full_actor, &mut all, start, None, N)? else {
        return Err("missing full run".into());
    };
    let full_ns = timer.elapsed().as_nanos();
    let timer = Instant::now();
    let Trial::Stopped(slot, decision) =
        trial(spec, actor, &mut partial, start, Some(&baseline), N)?
    else {
        return Err("missing prefix".into());
    };
    let stopped_ns = timer.elapsed().as_nanos();

    decision.check(&reference, &partial)?;
    if !all.turns.starts_with(&partial.turns)
        || !all
            .actions
            .iter()
            .zip(&partial.actions)
            .all(|(a, b)| a.starts_with(b))
    {
        return Err("not a prefix of full actions or counts".into());
    }
    let reports = [baseline, reference];
    let full = select_by_return(0..2, |&i| reports.get(i).cloned().ok_or("missing report"))?;
    if full.choice != slot {
        return Err("different choice".into());
    }
    let [direct, search] = &reports;
    let events = decision
        .finished
        .iter()
        .map(|(i, ep)| json!([i, ep.steps, ep.reward]))
        .collect::<Vec<_>>();
    let data = json!({
        "task":spec.name,"panel":panel,"i":index,"seed":seed,"test":test,"validation":start,
        "direct":ledger(&root,Some(direct))?,
        "search":ledger(&all,Some(search))?,
        "prefix":ledger(&partial,None)?,
        "events":events,"means":full.means,"pick":slot,
        "bounds":decision.rows.each_ref().map(BoundedReturns::mean_bounds),
        "task_limits":interval(spec.name)?,
        "elapsed_ns":[direct_ns,full_ns,stopped_ns]
    });
    println!("\nBATCH {data}");
    Ok(())
}
