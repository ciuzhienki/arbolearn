//! Freeze the halfway optimizer and fork late Double DQN interventions.
use arbolearn::rl::{
    Discrete, Env, Episode, Report, Runner,
    control::EpsilonGreedy,
    evaluate_batch, evaluate_batch_with, select_by_return,
    training::{PrioritizedTrainer, ReplayConfig, cosine_decay},
};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn_burn::{
    Dqn, DqnConfig, Mlp, MlpWeights, default_device,
    dqn::{QPolicy, Row, WeightedUpdate},
};
use serde_json::{Value, json};
use std::num::{NonZeroU64, NonZeroUsize};
#[path = "batch.rs"]
mod batch;
#[path = "screen.rs"]
mod screen;
#[path = "step.rs"]
mod step;
type View<const I: usize> = Discrete<[f32; I], usize>;
type Motion<const I: usize> =
    fn(&[f32; I], usize) -> std::result::Result<arbolearn::rl::Step<View<I>>, &'static str>;

type Review = fn(&Actor, u64, u64, [&Report; 3]) -> Result<()>;

pub(crate) struct Task<E, const I: usize> {
    pub name: &'static str,
    pub actions: usize,
    pub limit: usize,
    pub gamma: f64,
    pub success: fn(&E, &Episode) -> bool,
    pub inspect: fn(&[Outcome]) -> Result<Value>,
    pub motion: Motion<I>,
    pub review: Option<Review>,
    pub boundary: Option<fn(&Episode, &View<I>) -> usize>,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(crate) type Actor = QPolicy<Mlp, EpsilonGreedy>;
type Data<const I: usize> = Row<[f32; I]>;
const ROWS: usize = 4096;
const BATCH: usize = 64;
const TOTAL: usize = 1024;
const RATE: f64 = 0.003;
const TEST: usize = 128;

#[derive(Default)]
struct Average {
    sum: Option<MlpWeights>,
    samples: usize,
}

impl Average {
    fn add(&mut self, agent: &Dqn<Mlp>) -> Result<()> {
        let weights = agent.model().export()?;
        if let Some(sum) = &mut self.sum {
            if (sum.inputs, sum.hidden, sum.outputs)
                != (weights.inputs, weights.hidden, weights.outputs)
            {
                return Err("changed model shape".into());
            }
            for (dest, x) in sum.data.iter_mut().zip(weights.data) {
                *dest += x;
            }
        } else {
            self.sum = Some(weights);
        }
        self.samples += 1;
        Ok(())
    }
    fn finish(self, config: DqnConfig) -> Result<(Actor, Value)> {
        let mut weights = self.sum.ok_or("no synchronized snapshots")?;
        let extras = json!({"count":self.samples, "parameters":weights.data.len()});
        for x in &mut weights.data {
            *x /= self.samples as f64;
        }
        let dev = default_device();
        let model = Mlp::from_weights(&weights, &dev)?;
        let agent = Dqn::new(model, &dev, config)?;
        Ok((policy(&agent), extras))
    }
}

fn policy(agent: &Dqn<Mlp>) -> Actor {
    agent.policy(EpsilonGreedy::GREEDY)
}
fn mass(x: f32, power: f64) -> NonZeroU64 {
    let units = (1024. * (0.01 + f64::from(x.abs())).powf(power)).round();
    NonZeroU64::new(units as u64).unwrap_or(NonZeroU64::MIN)
}

fn learn<const I: usize>(
    replay: &mut PrioritizedTrainer<&Data<I>>,
    prioritize: bool,
    update: impl FnOnce(&[&Data<I>], &[f64]) -> Result<WeightedUpdate>,
) -> Result<WeightedUpdate> {
    replay
        .update(|samples, next| {
            let rows = samples.iter().map(|s| *s.row).collect::<Vec<_>>();
            let weights = samples.iter().map(|s| s.uniform_weight).collect::<Vec<_>>();
            let feedback = update(&rows, &weights)?;
            if prioritize {
                for (weight, &error) in next.iter_mut().zip(&feedback.errors) {
                    *weight = mass(error, 1.);
                }
            }
            Ok::<_, Box<dyn std::error::Error>>(feedback)
        })?
        .ok_or_else(|| "exhausted replay".into())
}

type Fit<'a, const I: usize> = (Dqn<Mlp>, PrioritizedTrainer<&'a Data<I>>, DqnConfig);

fn initialize<const I: usize>(
    rows: &[Data<I>],
    seed: u64,
    actions: usize,
    gamma: f64,
) -> Result<Fit<'_, I>> {
    let dev = default_device();
    let cfg = DqnConfig {
        gamma,
        learning_rate: RATE,
        sync_every: 64,
        ..Default::default()
    };
    let agent = Dqn::new(Mlp::new(I, 32, actions, &dev, seed)?, &dev, cfg)?;
    let mut replay =
        PrioritizedTrainer::new(ReplayConfig::offline(rows.len(), TOTAL, BATCH)?, seed + 2)?;
    for row in rows {
        replay.push(row, mass(1., 0.5));
    }
    Ok((agent, replay, cfg))
}

fn train<const I: usize>(
    rows: &[Data<I>],
    seed: u64,
    actions: usize,
    gamma: f64,
    mut validate: impl FnMut(&mut Actor) -> Result<()>,
) -> Result<(Vec<(&'static str, Actor)>, Value)> {
    let (mut agent, mut replay, cfg) = initialize(rows, seed, actions, gamma)?;
    let mut actors = Vec::new();
    for n in 1..=TOTAL / 2 {
        learn(&mut replay, true, |b, w| Ok(agent.update_weighted(b, w)?))?;
        if n == TOTAL / 4 || n == TOTAL / 2 {
            let mut a = policy(&agent);
            validate(&mut a)?;
            actors.push((if n == TOTAL / 4 { "quarter" } else { "half" }, a));
        }
    }
    let prefix = agent.clone();
    let stream = replay.clone();
    let mut hold = prefix.clone();
    let mut fixed = prefix.clone();
    let mut average = Average::default();
    // Only Flat writes priority feedback. Both controls receive the same rows, order, and importance corrections, including repeated draws.
    for step in 1..=TOTAL / 2 {
        let applied = learn(&mut replay, true, |b, w| {
            let result = agent.update_weighted(b, w)?;
            let hold_step = hold
                .at_rate(RATE)
                .with_target_sync(false)
                .weighted_bootstrap(b, w, Rule::Argmax)?;
            let labels = prefix
                .targets(b)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            let fixed_step = fixed
                .at_rate(RATE)
                .with_target_sync(false)
                .weighted_returns(b, &labels, w)?;
            if step == 1
                && (hold_step.errors != result.errors || fixed_step.errors != result.errors)
            {
                return Err("halfway forks use different labels".into());
            }
            Ok(result)
        })?;
        if applied.update.synced {
            if step == cfg.sync_every as usize
                && agent.model().export()? != hold.model().export()?
            {
                return Err("first sync changed the preceding optimizer step".into());
            }
            average.add(&agent)?;
        }
    }
    if hold.target().export()? != prefix.target().export()? || agent.updates() != TOTAL as u64 {
        return Err("bad target clock".into());
    }
    let mut last = policy(&agent);
    validate(&mut last)?;
    let (mut averaged, extra) = average.finish(cfg)?;
    validate(&mut averaged)?;
    actors.extend([
        ("flat", last),
        ("average", averaged),
        ("hold", policy(&hold)),
        ("fixed", policy(&fixed)),
    ]);
    // Each deployable training intervention continues with its own replay feedback.
    for name in ["uniform", "rate", "soft"] {
        let mut branch = prefix.clone();
        let mut sampling = stream.clone();
        if name == "uniform" {
            for i in 0..rows.len() {
                sampling
                    .set_priority(i, NonZeroU64::MIN)
                    .ok_or("missing replay item")?;
            }
        }
        let rates = cosine_decay(TOTAL / 2, RATE, 0.0003).ok_or("invalid decay")?;
        for rate in rates {
            let rule = if name == "soft" {
                Rule::EpsilonGreedy(0.1)
            } else {
                Rule::Argmax
            };
            let lr = if name == "rate" { rate } else { RATE };
            learn(&mut sampling, name != "uniform", |b, w| {
                Ok(branch.at_rate(lr).weighted_bootstrap(b, w, rule)?)
            })?;
        }
        actors.push((name, policy(&branch)));
    }
    Ok((actors, extra))
}

pub(crate) struct Outcome {
    pub name: &'static str,
    pub actor: Actor,
    pub report: Report,
    pub good: Vec<bool>,
}

fn residual<const I: usize>(actor: &Actor, data: &[Data<I>], gamma: f64) -> Result<Value> {
    let views = data.iter().map(|r| &r.observation).collect::<Vec<_>>();
    let children = data
        .iter()
        .filter(|r| r.next.backup(gamma).discount != 0.)
        .map(|r| &r.next.observation)
        .collect::<Vec<_>>();
    let mut next = actor.values(&children)?.into_iter();
    let mut squared = [0.; 3];
    let mut signed = [0.; 3];
    let mut counts = [0; 3];
    for (row, values) in data.iter().zip(actor.values(&views)?) {
        let edge = row.next.backup(gamma);
        let closed = edge.discount == 0.;
        let future = if closed {
            0.
        } else {
            Rule::Argmax.expected(&next.next().ok_or("short read")?)?
        };
        let idx = row
            .observation
            .actions
            .iter()
            .position(|&a| a == row.action)
            .ok_or("missing action")?;
        let value = *values.get(idx).ok_or("missing value")?;
        let delta = edge.td_error(value, future);
        let kind = if !closed {
            0
        } else if edge.reward > 0. {
            1
        } else {
            2
        };
        counts[kind] += 1;
        signed[kind] += delta;
        squared[kind] += delta * delta;
    }
    if next.next().is_some() || counts.iter().sum::<usize>() != data.len() {
        return Err("bad layout".into());
    }
    Ok(json!({"count":counts,"sum":signed,"sq":squared}))
}

pub(crate) fn run<E, const I: usize>(spec: Task<E, I>) -> Result<()>
where
    E: Env<Action = usize, Observation = View<I>, Reward = f64> + Default,
    E::Error: std::fmt::Debug + 'static,
{
    let Task {
        name: task,
        actions,
        limit,
        gamma,
        success,
        inspect,
        ..
    } = spec;
    let intervention = std::env::var_os("STEP_PANEL").is_some();
    let panel = std::env::var(if intervention {
        "STEP_PANEL"
    } else {
        "QUALITY_PANEL"
    })?;
    let range = match (panel.as_str(), intervention) {
        ("pilot", _) => 0..1,
        ("a", false) | ("c", true) => 0..8,
        ("b", false) | ("d", true) => 8..16,
        _ => return Err("unregistered panel".into()),
    };
    for i in range {
        let (seed, test) = if panel == "pilot" {
            (31, 913)
        } else if intervention {
            (9451701 + 113 * i, 17378011 + 13001 * i)
        } else {
            (8710307 + 113 * i, 14370001 + 13001 * i)
        };
        let mut source = Runner::new(E::default(), seed + 1)
            .with_time_limit(NonZeroUsize::new(limit).ok_or("bad horizon")?);
        let mut uniform = |obs: &View<I>, rng: &mut Rng| {
            EpsilonGreedy::UNIFORM.choose(obs, &vec![0.; obs.actions.len()], rng)
        };
        let data = (0..ROWS)
            .map(|_| source.step(&mut uniform))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if intervention {
            let (mut agent, mut replay, _) = initialize(&data, seed, actions, gamma)?;
            for _ in 0..TOTAL {
                learn(&mut replay, true, |b, w| Ok(agent.update_weighted(b, w)?))?;
            }
            if std::env::var_os("TRACE_WIDTH").is_some() {
                batch::width::run(&spec, &agent, &panel, i, seed, test)?;
            } else if std::env::var_os("TRACE_BATCH").is_some() {
                batch::run(&spec, policy(&agent), &panel, i, seed, test)?;
            } else if std::env::var_os("TRACE_VALIDATION").is_some() {
                screen::run(&spec, &agent, &panel, i, seed, test)?;
            } else {
                step::run(&spec, policy(&agent), &panel, i, seed, test)?;
            }
            continue;
        }
        let mut validation = Vec::new();
        let mut stop = None;
        let (actors, weights) = train(&data, seed, actions, gamma, |actor| {
            validation.push(evaluate_batch(
                E::default,
                actor,
                test + 1009,
                32,
                limit,
                32,
            )?);
            if validation.len() == 2 {
                stop = Some(
                    select_by_return(0..2, |&i| {
                        validation.get(i).cloned().ok_or("absent interim")
                    })?
                    .choice
                        == 0,
                );
            }
            Ok(())
        })?;
        let read = |&i: &usize| validation.get(i).cloned().ok_or("absent final");
        let pick = select_by_return(0..3, read)?;
        let checkpoint = select_by_return([1, 2], read)?;
        let export = select_by_return([2, 3], read)?;
        let decisions = validation
            .iter()
            .map(Report::mean_reward)
            .collect::<Vec<_>>();
        let validation_steps = validation
            .iter()
            .map(|r| r.episodes().iter().map(|e| e.steps).sum::<usize>())
            .collect::<Vec<_>>();
        let early = if stop.ok_or("interim not locked")? {
            0
        } else {
            pick.choice
        };
        let mut outcomes = Vec::new();

        for (name, mut actor) in actors {
            let mut good = vec![false; TEST];
            let report = evaluate_batch_with(
                E::default,
                &mut actor,
                test,
                TEST,
                limit,
                32,
                |i, env, ep, _| {
                    if let Some(ok) = good.get_mut(i) {
                        *ok = success(env, ep);
                    }
                },
            )?;
            outcomes.push(Outcome {
                name,
                actor,
                report,
                good,
            });
        }
        let diagnosis = inspect(&outcomes)?;
        let mut summaries = serde_json::Map::new();
        for outcome in &outcomes {
            let report = &outcome.report;
            let failed = outcome
                .good
                .iter()
                .enumerate()
                .filter_map(|(j, &ok)| (!ok).then_some(j))
                .collect::<Vec<_>>();
            summaries.insert(
                outcome.name.into(),
                json!({
                    "reward":report.mean_reward(),
                    "steps":report.episodes().iter().map(|e|e.steps).sum::<usize>(),
                    "timeouts":report.truncated(),
                    "failed":failed,
                    "residual":residual(&outcome.actor,&data,gamma)?,
                }),
            );
        }
        let record = json!({
            "task":task,"panel":panel,"i":i,"seed":seed,"test":test,
            "early":early,"post":pick.choice,"pair":checkpoint.choice,"export":export.choice,"valid":decisions,"valid_steps":validation_steps,
            "weights":weights,"scores":summaries,"diagnosis":diagnosis,
        });
        println!("\nQUALITY {record}");
    }
    Ok(())
}
