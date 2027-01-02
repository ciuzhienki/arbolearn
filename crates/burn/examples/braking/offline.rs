//! Hold actions, rewards, network initialization, and training order fixed. Compare return estimates and the effect of subtracting an action-independent baseline.

use super::{
    Cart, Dqn, DqnConfig, Env, EpsilonGreedy, LIMIT, Mlp, NonZeroUsize, Result, Rng, Row, Runner,
    View, device, score,
};
use arbolearn::rl::{
    ActionEvaluator, BatchInput, BatchPolicy, Decision, End, Step,
    control::ValuePolicy,
    planning::{
        Deterministic, Model, Nested, OneStep, PlanError, Planner, Play, PriorScope, ScoreUse,
        Scored,
    },
    returns::{TraceConfig, reanalyze_advantages, reanalyze_returns},
};
use arbolearn::root::{Rule, TrainingTargets};
use arbolearn::search::Noise;
#[path = "offline/budget.rs"]
mod budget;
#[path = "offline/planning.rs"]
mod planning;
#[path = "offline/priority.rs"]
pub(super) mod priority;
use std::num::NonZeroU32;

type Sample = Row<[f32; 2]>;
const ROWS: usize = 4096;
const BATCH: usize = 64;
const EPOCHS: usize = 16;
const GAMMA: f64 = 0.95;

#[derive(Clone, Copy, Debug)]
enum Teacher {
    Expected,
    Tree,
    Retrace,
    Lagged,
    Double,
    Reverse,
    Lookahead,
    Root,
    Search,
}

fn collect(seed: u64) -> Result<Vec<Sample>> {
    let mut runner = Runner::new(Cart::default(), seed)
        .with_time_limit(NonZeroUsize::new(LIMIT).ok_or("empty time limit")?);
    let mut random = |obs: &View, rng: &mut Rng| EpsilonGreedy::UNIFORM.choose(obs, &[0.; 3], rng);
    let mut rows = Vec::with_capacity(ROWS);
    for _ in 0..ROWS {
        rows.push(runner.step(&mut random)?);
    }
    Ok(rows)
}

// Each simulator sees the rounded observations available to the learner.
fn motion(
    &[position, velocity]: &[f32; 2],
    action: usize,
) -> std::result::Result<Step<View>, &'static str> {
    Cart {
        position: f64::from(position),
        velocity: f64::from(velocity) * 0.4,
    }
    .step(&action, &mut Rng::new(0))
}

fn simulator() -> Result<impl Model<[f32; 2], usize, Utility = f64, Handle = [f32; 2]>> {
    Ok(Deterministic::new(GAMMA, motion, |_| 0.)?)
}

#[derive(Clone, Copy, Debug)]
enum Baseline {
    None,
    Constant,
    Distance,
    Value,
}

// Subtract the same number for every action at a given state. The fitted scores with a baseline are only for comparing actions.
fn labels(
    rows: &[Sample],
    cfg: TraceConfig,
    target: &mut impl ActionEvaluator<View, usize, Error = PlanError>,
    baseline: Baseline,
) -> Result<Vec<f64>> {
    let behavior = |info: &arbolearn::rl::control::Behavior| Some(info.probability);
    if matches!(baseline, Baseline::Value) {
        return Ok(reanalyze_advantages(rows, target, cfg, behavior)?
            .into_iter()
            .map(|label| label.advantage)
            .collect());
    }
    let mut values = reanalyze_returns(rows, target, cfg, behavior)?;
    match baseline {
        Baseline::None | Baseline::Value => {}
        Baseline::Constant => {
            let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
            for v in &mut values {
                *v -= mean;
            }
        }
        Baseline::Distance => {
            for (v, row) in values.iter_mut().zip(rows) {
                let [x, _] = row.observation.state;
                *v -= f64::from(x.abs());
            }
        }
    }
    Ok(values)
}

fn planned(
    rows: &[Sample],
    cfg: TraceConfig,
    teacher: Teacher,
    baseline: Baseline,
) -> Result<Vec<f64>> {
    let mut model = simulator()?;
    if matches!(teacher, Teacher::Search | Teacher::Root) {
        let mut planner = Planner::new(model, 32);
        planner.spec.noise = Noise::Zero;
        let mut target = planner.recurrent();
        if matches!(teacher, Teacher::Root) {
            target = target.with_horizon(NonZeroU32::MIN);
        }
        labels(rows, cfg, &mut target, baseline)
    } else {
        labels(rows, cfg, &mut OneStep::new(&mut model), baseline)
    }
}

fn train(
    seed: u64,
    rows: &[Sample],
    teacher: Teacher,
    lambda: f64,
    baseline: Baseline,
    audit: bool,
    evaluation: u64,
) -> Result<()> {
    let device = device();
    let model = Mlp::new(2, 32, 3, &device, seed)?;
    let mut agent = Dqn::new(
        model,
        &device,
        DqnConfig {
            gamma: GAMMA,
            learning_rate: 0.003,
            // Refresh labels at every epoch. A target synchronized on each refresh would coincide with the online selector, hiding any difference between the estimators.
            sync_every: (ROWS / BATCH) as u64
                * if matches!(
                    teacher,
                    Teacher::Double | Teacher::Lagged | Teacher::Reverse
                ) {
                    2
                } else {
                    1
                },
            ..Default::default()
        },
    )?;
    let cfg = TraceConfig {
        gamma: GAMMA,
        lambda,
        batch_limit: NonZeroUsize::new(256),
        seed,
    };
    // An unchanged simulator needs one reanalysis.
    let fixed = match teacher {
        Teacher::Lookahead | Teacher::Root | Teacher::Search => {
            Some(planned(rows, cfg, teacher, baseline)?)
        }
        _ => None,
    };
    let mut rng = Rng::new(seed.wrapping_add(2));
    let mut order = arbolearn::rl::training::EpochOrder::flat(rows.len())?;
    let mut batch = Vec::with_capacity(BATCH);
    let mut targets = Vec::with_capacity(BATCH);
    for _ in 0..EPOCHS {
        let fresh;
        let labels = if let Some(values) = &fixed {
            values
        } else {
            let exploration = EpsilonGreedy::new(0.15)?;
            let behavior = |info: &arbolearn::rl::control::Behavior| match teacher {
                Teacher::Tree | Teacher::Expected => None,
                _ => Some(info.probability),
            };
            fresh = match teacher {
                Teacher::Double => {
                    reanalyze_returns(rows, &mut agent.double_policy(exploration), cfg, behavior)?
                }
                Teacher::Reverse => {
                    let mut reverse =
                        ValuePolicy::new(agent.target_policy(exploration), exploration)
                            .with_critic(agent.policy(exploration));
                    reanalyze_returns(rows, &mut reverse, cfg, behavior)?
                }
                _ => reanalyze_returns(rows, &mut agent.target_policy(exploration), cfg, behavior)?,
            };
            &fresh
        };
        for indices in order.shuffle(&mut rng).chunks(BATCH) {
            batch.clear();
            targets.clear();
            for &i in indices {
                batch.push(rows.get(i).ok_or("missing row")?);
                targets.push(*labels.get(i).ok_or("missing label")?);
            }
            agent.update_returns(&batch, &targets)?;
        }
    }
    print!("Seed {seed}, {teacher:?}, lambda {lambda}, ");
    if !matches!(baseline, Baseline::None) {
        print!("subtract {baseline:?}, ");
    }
    let successes = score(&agent, evaluation)?;
    let investigate = successes < 128 && !matches!(baseline, Baseline::None);
    if investigate {
        inspect_failures(&agent, evaluation)?;
    }
    if audit && matches!(teacher, Teacher::Double) {
        planning::compare(&agent, seed, evaluation)?;
    }
    if audit || investigate {
        let mut finish = Finish {
            policy: agent.policy(EpsilonGreedy::GREEDY),
            skipped: 0,
            farther: 0,
        };
        print!("Finish {seed}, {teacher:?}, lambda {lambda}, ");
        super::evaluate(&mut finish, evaluation)?;
        println!(
            "Skipped {}  stopped farther {}",
            finish.skipped, finish.farther
        );
    }
    Ok(())
}

// Replay failed fits on the same starts with the action history attached to the environment.
fn inspect_failures(agent: &Dqn<Mlp>, seed: u64) -> Result<()> {
    use arbolearn::rl::{EnvExt, evaluate_batch_with};
    let record = || {
        Cart::default().with_memory(Vec::new(), |path, last, obs| {
            path.push((last.map(|(&a, _)| a), obs.state));
            obs
        })
    };
    evaluate_batch_with(
        record,
        &mut agent.policy(EpsilonGreedy::GREEDY),
        seed,
        128,
        LIMIT,
        32,
        |i, env, episode, _| {
            if episode.end != End::Terminated || !env.inner.stopped() {
                println!(
                    "Episode {i}, {:?}, actions and observations {:?}",
                    episode.end, env.memory
                );
            }
        },
    )?;
    Ok(())
}

// Give the student a perfect final decision whenever a single thrust can stop the cart.
// Return only the corrected action. The original policy probabilities would be misleading here.
struct Finish<P> {
    policy: P,
    skipped: usize,
    farther: usize,
}

impl<P: BatchPolicy<View, Action = usize>> BatchPolicy<View> for Finish<P>
where
    P::Error: std::error::Error + 'static,
{
    type Action = usize;
    type Info = ();
    type Error = Box<dyn std::error::Error>;

    fn act_batch(&mut self, inputs: &mut [BatchInput<View>]) -> Result<Vec<Decision<usize>>> {
        let choices = self.policy.act_batch(inputs)?;
        let mut actions = Vec::with_capacity(choices.len());
        for (choice, input) in choices.into_iter().zip(inputs) {
            let obs = input.observation();
            let mut chosen = None;
            let mut best = (choice.action, f32::INFINITY);
            for &action in &obs.actions {
                let step = motion(&obs.state, action)?;
                let [position, _] = step.observation.state;
                let distance = position.abs();
                if step.end == End::Terminated && distance <= 0.13 {
                    if action == choice.action {
                        chosen = Some(distance);
                    }
                    if distance < best.1 {
                        best = (action, distance);
                    }
                }
            }
            if best.1.is_finite() {
                self.skipped += usize::from(chosen.is_none());
                self.farther += usize::from(chosen.is_some_and(|d| d > best.1));
            }
            actions.push(Decision::new(best.0));
        }
        Ok(actions)
    }
}

// The label of each alternative is a one-step backup of a fresh teacher's value.
fn labels_policy<T>(teacher: T, evaluation: u64) -> Result<()>
where
    T: BatchPolicy<View, Action = usize, Info = TrainingTargets<usize>>,
{
    let mut model = Scored::new(simulator()?, Nested::new(teacher, 0), ScoreUse::Value);
    model.scope = PriorScope::Interior;
    let mut policy = ValuePolicy::new(OneStep::new(&mut model), Rule::GREEDY);
    super::evaluate(&mut policy, evaluation)?;
    Ok(())
}

fn teachers(evaluation: u64) -> Result<()> {
    print!("Direct Lookahead, ");
    super::evaluate(&mut OneStep::new(&mut simulator()?), evaluation)?;
    let mut planner = Planner::new(simulator()?, 32);
    planner.spec.noise = Noise::Zero;
    print!("Labels Lookahead, ");
    labels_policy(
        ValuePolicy::new(OneStep::new(&mut simulator()?), Rule::GREEDY),
        evaluation,
    )?;
    print!("Labels Root, ");
    labels_policy(
        planner.recurrent().with_horizon(NonZeroU32::MIN),
        evaluation,
    )?;
    print!("Labels Search, ");
    labels_policy(planner.recurrent(), evaluation)?;
    for play in [Play::Recommended, Play::Improved] {
        planner.play = play;
        print!("Direct Root {play:?}, ");
        super::evaluate(
            &mut planner.recurrent().with_horizon(NonZeroU32::MIN),
            evaluation,
        )?;
        print!("Direct Search {play:?}, ");
        super::evaluate(&mut planner.recurrent(), evaluation)?;
    }
    Ok(())
}

pub(super) fn compare(seeds: &[u64], mode: &str, evaluation: u64) -> Result<()> {
    println!("Evaluation seed {evaluation}");
    if mode == "--offline-plan" {
        planning::baseline(evaluation)?;
    }
    let audit = mode == "--offline-audit";
    if audit {
        teachers(evaluation)?;
    }
    for &seed in seeds {
        let rows = collect(seed.wrapping_add(1))?;
        if mode == "--offline-plan" {
            train(
                seed,
                &rows,
                Teacher::Double,
                0.85,
                Baseline::None,
                true,
                evaluation,
            )?;
            continue;
        }
        if mode == "--offline-double" {
            for teacher in [
                Teacher::Retrace,
                Teacher::Lagged,
                Teacher::Double,
                Teacher::Reverse,
            ] {
                train(
                    seed,
                    &rows,
                    teacher,
                    0.85,
                    Baseline::None,
                    false,
                    evaluation,
                )?;
            }
            continue;
        }
        if mode == "--offline-baseline" {
            for teacher in [Teacher::Lookahead, Teacher::Search] {
                for offset in [
                    Baseline::None,
                    Baseline::Constant,
                    Baseline::Distance,
                    Baseline::Value,
                ] {
                    train(seed, &rows, teacher, 0., offset, false, evaluation)?;
                }
            }
            continue;
        }
        if audit {
            for teacher in [Teacher::Lookahead, Teacher::Root, Teacher::Search] {
                for lambda in [0., 0.85] {
                    train(
                        seed,
                        &rows,
                        teacher,
                        lambda,
                        Baseline::None,
                        audit,
                        evaluation,
                    )?;
                }
            }
            continue;
        }
        for teacher in [
            Teacher::Expected,
            Teacher::Tree,
            Teacher::Retrace,
            Teacher::Lookahead,
            Teacher::Search,
        ] {
            let lambda = if matches!(teacher, Teacher::Expected) {
                0.
            } else {
                0.85
            };
            train(
                seed,
                &rows,
                teacher,
                lambda,
                Baseline::None,
                audit,
                evaluation,
            )?;
        }
    }
    Ok(())
}

#[test]
fn changing_the_query_batch_size_preserves_the_corrected_cart_returns() {
    let rows = collect(11).unwrap();
    let sample = &rows[..64];
    for teacher in [Teacher::Lookahead, Teacher::Root, Teacher::Search] {
        let cfg = TraceConfig {
            gamma: GAMMA,
            lambda: 0.85,
            ..Default::default()
        };
        for baseline in [Baseline::None, Baseline::Value] {
            let a = planned(sample, cfg, teacher, baseline).unwrap();
            let b = planned(
                sample,
                TraceConfig {
                    batch_limit: NonZeroUsize::new(3),
                    ..cfg
                },
                teacher,
                baseline,
            )
            .unwrap();
            assert_eq!(a, b);
            assert_eq!(a.len(), sample.len());
        }
    }
}
