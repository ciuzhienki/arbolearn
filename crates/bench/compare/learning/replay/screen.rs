//! Keep all 32 validation starts in their original order for cost attribution.
use super::{Actor, Dqn, Mlp, Result, Task, View, policy};
use super::{EpsilonGreedy, Rng, default_device};
use arbolearn::rl::{
    BatchInput, BatchPolicy, Decision, Env, Episode, Report,
    control::{Scorer, ValuePolicy},
    evaluate_batch_with,
    planning::{Deterministic, OneStep, PriorScope, ScoreUse, Scored},
    select_by_return,
};
use arbolearn::root::Rule;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};

const N: usize = 32;

#[derive(Default)]
struct Ledger {
    edges: RefCell<Vec<bool>>,
    neural: Cell<usize>,
}
struct Row<const I: usize> {
    seeds: Vec<Rng>,
    states: Vec<View<I>>,
    initial: Vec<f64>,
    actions: Vec<usize>,
    edges: usize,
    leaves: usize,
}
struct Monitor<'a, P, const I: usize> {
    policy: P,
    book: &'a Ledger,
    expands: bool,
    rows: Vec<Row<I>>,
    lanes: [usize; N],
}

impl<const I: usize, P> BatchPolicy<View<I>> for Monitor<'_, P, I>
where
    P: BatchPolicy<View<I>, Action = usize>,
    P::Error: std::fmt::Debug,
{
    type Action = usize;
    type Info = usize;
    type Error = String;

    fn act_batch(
        &mut self,
        batch: &mut [BatchInput<View<I>>],
    ) -> std::result::Result<Vec<Decision<usize, usize>>, String> {
        self.book.edges.borrow_mut().clear();
        self.book.neural.set(0);
        let mut streams = batch
            .iter_mut()
            .map(|input| input.parts().1.clone())
            .collect::<Vec<_>>()
            .into_iter();
        let labels = self.policy.act_batch(batch).map_err(|e| format!("{e:?}"))?;
        let saved = self.book.edges.borrow();
        let mut edges = saved.as_slice();
        if saved.iter().filter(|&&x| x).count() != self.book.neural.get()
            || labels.len() != batch.len()
        {
            return Err("invalid root or leaf count".into());
        }
        let mut result = Vec::with_capacity(labels.len());
        for (input, label) in batch.iter().zip(labels) {
            let lane = self.lanes.get_mut(input.lane()).ok_or("missing lane")?;
            let obs = input.observation();
            if input.first() {
                *lane = self.rows.len();
                self.rows.push(Row {
                    states: Vec::new(),
                    seeds: Vec::new(),
                    initial: obs.state.map(f64::from).to_vec(),
                    actions: Vec::new(),
                    edges: 0,
                    leaves: 0,
                });
            }
            let row = self.rows.get_mut(*lane).ok_or("not started")?;
            row.actions.push(label.action);
            if self.expands {
                let (current, next) = edges
                    .split_at_checked(obs.actions.len())
                    .ok_or("short expansion")?;
                row.edges += current.len();
                row.leaves += current.iter().filter(|&&live| live).count();
                edges = next;
            } else {
                row.states.push(obs.clone());
                row.seeds
                    .push(streams.next().ok_or("missing random stream")?);
            }
            result.push(Decision {
                action: label.action,
                info: *lane,
            });
        }
        if !edges.is_empty() {
            return Err("extra edges".into());
        }
        Ok(result)
    }
}

type Measurement<const I: usize> = (Report, Vec<Value>, Vec<Row<I>>);

fn measure<E, const I: usize, P>(
    spec: &Task<E, I>,
    policy: P,
    book: &Ledger,
    expands: bool,
    seed: u64,
    width: usize,
) -> Result<Measurement<I>>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
    P: BatchPolicy<View<I>, Action = usize>,
    P::Error: std::fmt::Debug,
{
    let mut monitor = Monitor {
        policy,
        book,
        expands,
        rows: Vec::new(),
        lanes: [usize::MAX; N],
    };
    let mut ended = [None; N];
    let report = evaluate_batch_with(
        E::default,
        &mut monitor,
        seed,
        N,
        spec.limit,
        width,
        |i, env, ep, last| {
            if last.info == i
                && let Some(slot) = ended.get_mut(i)
            {
                *slot = Some((spec.success)(env, ep));
            }
        },
    )?;
    if monitor.rows.len() != N {
        return Err("missing trial".into());
    }
    let mut data = Vec::new();
    for ((row, episode), done) in monitor.rows.iter().zip(report.episodes()).zip(ended) {
        let Episode { reward, steps, end } = episode;
        if *steps != row.actions.len() {
            return Err("incomplete trajectory".into());
        }
        data.push(json!({
            "initial":row.initial,"actions":row.actions,
            "reward":reward,"steps":steps,"end":format!("{end:?}"),
            "success":done.ok_or("wrong finish order")?,
            "edges":row.edges,"leaves":row.leaves,
        }));
    }
    Ok((report, data, monitor.rows))
}

pub(super) fn run<E, const I: usize>(
    spec: &Task<E, I>,
    agent: &Dqn<Mlp>,
    panel: &str,
    index: u64,
    seed: u64,
    test: u64,
) -> Result<()>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let validation = test + 1009;
    let actor = policy(agent);
    let control = Dqn::new(
        agent.model().clone().with_reductions(),
        &default_device(),
        agent.config(),
    )?;
    let explicit = policy(&control);
    let mut paths = Vec::new();
    let trials = run_widths(spec, &actor, validation, Some(&mut paths))?;
    let reduced = run_widths(spec, &explicit, validation, None)?;
    let record = json!({"panel":panel,"task":spec.name,"i":index,"seed":seed,"test":test,"validation":validation,"widths":trials,"explicit":reduced});
    println!("\nSCREEN {record}");
    for case in widths(agent, &actor, &explicit, &paths)? {
        let row = json!({"seed":seed,"task":spec.name,"panel":panel,"case":case});
        println!("\nWIDTH {row}");
    }
    Ok(())
}

fn run_widths<E, const I: usize>(
    spec: &Task<E, I>,
    actor: &Actor,
    validation: u64,
    mut keep: Option<&mut Vec<Vec<Row<I>>>>,
) -> Result<Vec<Value>>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let mut trials = Vec::new();
    for width in [N, 1] {
        let book = Ledger::default();
        let dynamics = |state: &[f32; I], action| {
            let next = (spec.motion)(state, action)?;
            book.edges
                .borrow_mut()
                .push(next.backup(spec.gamma).discount != 0.);
            Ok::<_, &'static str>(next)
        };
        let mut leaf = actor.clone();
        let value = ValuePolicy::new(
            |views: &[&View<I>]| {
                book.neural.set(book.neural.get() + views.len());
                leaf.scores(views)
            },
            Rule::GREEDY,
        );
        let mut model = Scored::new(
            Deterministic::new(spec.gamma, dynamics, |_| 0.)?,
            value,
            ScoreUse::Value,
        );
        model.scope = PriorScope::Interior;
        let (direct, a, direct_path) =
            measure(spec, actor.clone(), &book, false, validation, width)?;
        if let Some(paths) = keep.as_mut() {
            paths.push(direct_path);
        }
        let (search, b, _) = measure(
            spec,
            OneStep::new(&mut model),
            &book,
            true,
            validation,
            width,
        )?;
        let reports = [direct, search];
        let picked = select_by_return(0..2, |&i| reports.get(i).cloned().ok_or("missing report"))?;
        trials.push(json!({"width":width,"direct":a,"search":b,"means":reports.each_ref().map(Report::mean_reward),"pick":picked.choice}));
    }
    Ok(trials)
}

/// Re-evaluate the first Direct disagreement on the identical observation.
/// Keep the original slot and compacted batch, then vary only the shape.
fn widths<const I: usize>(
    agent: &Dqn<Mlp>,
    actor: &Actor,
    explicit: &Actor,
    paths: &[Vec<Row<I>>],
) -> Result<Vec<Value>> {
    let [wide, single] = paths else {
        return Err("expected both widths".into());
    };
    let mut cases = Vec::new();
    for (id, (left, right)) in wide.iter().zip(single).enumerate() {
        let Some(time) = left
            .actions
            .iter()
            .zip(&right.actions)
            .position(|(x, y)| x != y)
        else {
            if left.actions != right.actions {
                return Err("different horizon for identical decisions".into());
            }
            continue;
        };
        let view = left.states.get(time).ok_or("missing state")?;
        if right.states.get(time) != Some(view) {
            return Err("different pre-decision states".into());
        }
        let rng = left.seeds.get(time).ok_or("missing random stream")?;
        if right.seeds.get(time) != Some(rng) {
            return Err("different pre-decision random streams".into());
        }
        let batch = wide
            .iter()
            .filter_map(|row| row.states.get(time))
            .collect::<Vec<_>>();
        let slot = batch
            .iter()
            .position(|x| std::ptr::eq(*x, view))
            .ok_or("missing batch row")?;
        let actual = actor.values(&batch)?;
        let q = actual.get(slot).ok_or("missing Q")?;
        let narrow = actor.values(&[view])?.pop().ok_or("missing singleton Q")?;
        let mut probs = Vec::new();
        for (row, values) in [(left, q), (right, &narrow)] {
            let decision = EpsilonGreedy::GREEDY.choose(view, values, &mut rng.clone())?;
            if row.actions.get(time) != Some(&decision.action) {
                return Err("failed action replay".into());
            }
            probs.push(decision.info.probability);
        }
        let sweep = replicas(actor, view)?;
        let reduced = replicas(explicit, view)?;
        let model = agent.model().export()?;
        cases.push(json!({"id":id,"time":time,"width":batch.len(),"slot":slot,
            "state":view.state.map(f64::from).to_vec(),"actions":view.actions,
            "scores":q,"single":narrow,"probabilities":probs,
            "sweep":sweep,"reduced":reduced,"shape":[model.inputs,model.hidden,model.outputs],
            "parameters":model.data
        }));
    }
    Ok(cases)
}

/// Vary width and insertion point, keeping every input identical.
fn replicas<const I: usize>(actor: &Actor, view: &View<I>) -> Result<Vec<Value>> {
    let mut sweep = Vec::new();
    for width in 1..=N {
        let predictions = actor.values(&vec![view; width])?;
        // Store runs of identical adjacent scores, including tail rows.
        let mut runs = Vec::new();
        let mut previous = None;
        for (j, scores) in predictions.iter().enumerate() {
            if previous != Some(scores) {
                runs.push(json!([j, scores]));
                previous = Some(scores);
            }
        }
        sweep.push(Value::Array(runs));
    }
    Ok(sweep)
}
