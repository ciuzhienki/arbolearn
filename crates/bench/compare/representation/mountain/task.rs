//! Match physical steps and maximum forecast work across commitment lengths.
use super::{Env, Frame, Model, MountainCar, ORDER, Result, Rng, fit, fitted, training};
use arbolearn::rl::{
    Discrete, End, EnvExt,
    options::{Input, Options, Sequences, Stop},
};
use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[path = "replan.rs"]
pub(super) mod replan;

const DURATIONS: [usize; 4] = [1, 2, 4, 8];
const VALIDATION: u64 = 16;
const TEST: u64 = 64;

#[derive(Clone, Copy)]
enum Rule<'a> {
    Sign,
    Predict(&'a Model, fn(f64) -> f64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Review {
    None,
    Turn,
    Once(usize),
}

#[derive(Default)]
struct Episode {
    reward: f64,
    goals: usize,
    steps: usize,
    decisions: usize,
    predictions: usize,
    reviews: usize,
    switches: usize,
    first_switch: Option<usize>,
    first_turn: Option<usize>,
}

fn play(rule: Rule<'_>, duration: usize, seed: u64) -> Result<Episode> {
    rollout(rule, duration, duration, Review::None, seed)
}

fn rollout(
    rule: Rule<'_>,
    horizon: usize,
    duration: usize,
    review: Review,
    seed: u64,
) -> Result<Episode> {
    let mut programs = Sequences::default();
    for action in ORDER {
        programs.insert(3 + action, std::iter::repeat_n(action, duration))?;
    }
    let limit = NonZeroUsize::new(duration).ok_or("empty program")?;
    let mut options = Options::new(programs, 1., limit)?;
    let interrupt = Arc::new(AtomicBool::new(false));
    if review != Review::None {
        options = options.with_interrupt(interrupt.clone());
    }
    // Memory is inside the option so every physical step updates the displacement.
    let mut task = MountainCar::default().with_memory(None::<f64>, |last, _, obs| {
        let [x, _] = obs.state;
        let x = f64::from(x);
        let lag = x - last.replace(x).unwrap_or(x);
        Discrete::new(Frame { x, lag }, obs.actions)
    });
    let mut rng = Rng::new(seed);
    let mut obs = task.reset(&mut rng)?;
    let mut score = Episode::default();
    let mut previous = None;
    loop {
        let action = match rule {
            Rule::Sign => {
                if obs.state.lag < 0. {
                    0
                } else {
                    2
                }
            }
            Rule::Predict(model, priority) => {
                let (choice, _) = model.choose(obs.state, horizon, priority)?;
                score.predictions += ORDER.len() * horizon;
                *ORDER.get(choice).ok_or("missing action")?
            }
        };
        let extra = interrupt.swap(false, Ordering::Relaxed);
        if previous.is_some_and(|a| a != action) {
            score.first_switch.get_or_insert(score.steps);
            score.switches += usize::from(extra);
        }
        previous = Some(action);
        // An extra decision changes only the remainder of this interval.
        let interval = NonZeroUsize::new(duration - score.steps % duration).ok_or("interval")?;
        let left = NonZeroUsize::new(MountainCar::LIMIT - score.steps).ok_or("deadline")?;
        let input = Input::new(obs, 3 + action, seed)
            .with_remaining(left)
            .with_limit(interval);
        let mut t = score.steps;
        let out = options.run(input, |s, a| {
            let step = task.step(a, &mut rng)?;
            t += 1;
            let reversed = s.state.lag * step.observation.state.lag < 0.;
            if reversed {
                score.first_turn.get_or_insert(t);
            }
            if !t.is_multiple_of(duration)
                && !step.end.done()
                && (review == Review::Once(t) || (review == Review::Turn && reversed))
            {
                interrupt.store(true, Ordering::Relaxed);
            }
            Ok::<_, arbolearn_envs::Error>(step)
        })?;
        score.steps += out.info.duration.get();
        score.decisions += 1;
        score.reward += out.info.reward_sum;
        if out.next.end.done() {
            score.goals = usize::from(out.next.end == End::Terminated);
            let work = options.work();
            assert_eq!(work.environment_steps, score.steps as u64);
            assert_eq!(work.decisions, score.decisions as u64);
            assert_eq!(score.reward, -(score.steps as f64));
            assert_eq!(
                score.decisions,
                score.steps.div_ceil(duration) + score.reviews
            );
            if horizon == duration && review == Review::None {
                assert!(score.predictions <= ORDER.len() * MountainCar::LIMIT);
            }
            return Ok(score);
        }
        if out.info.stop == Stop::Interrupted {
            score.reviews += 1;
        } else {
            assert_eq!(out.info.duration, interval);
        }
        obs = out.next.observation;
    }
}

fn total(runs: &[Episode]) -> Episode {
    let mut result = Episode::default();
    for e in runs {
        result.reward += e.reward;
        result.goals += e.goals;
        result.steps += e.steps;
        result.decisions += e.decisions;
        result.predictions += e.predictions;
        result.reviews += e.reviews;
        result.switches += e.switches;
    }
    result
}

fn paired(test: &[Episode], baseline: &[Episode], first: u64) -> String {
    assert_eq!(test.len(), baseline.len());
    let (mut wins, mut losses) = (0, 0);
    let (mut worst, mut seed) = (f64::INFINITY, first);
    for (i, (a, b)) in test.iter().zip(baseline).enumerate() {
        let gain = a.reward - b.reward;
        wins += usize::from(gain > 0.);
        losses += usize::from(gain < 0.);
        if gain < worst {
            worst = gain;
            seed = first + i as u64;
        }
    }
    format!("{wins},{losses},{seed},{worst}")
}

struct Candidate<'a> {
    name: &'static str,
    rule: Rule<'a>,
    duration: usize,
    validation: Episode,
    selected: bool,
    test: Vec<Episode>,
}

fn validate<'a>(name: &'static str, rule: Rule<'a>, first: u64) -> Result<Vec<Candidate<'a>>> {
    let mut rows = Vec::new();
    let mut best = f64::NEG_INFINITY;
    let mut picked = 0;
    for duration in DURATIONS {
        let runs = (first..first + VALIDATION)
            .map(|seed| play(rule, duration, seed))
            .collect::<Result<Vec<_>>>()?;
        let validation = total(&runs);
        if validation.reward > best {
            picked = rows.len();
            best = validation.reward;
        }
        rows.push(Candidate {
            name,
            rule,
            duration,
            validation,
            selected: false,
            test: Vec::new(),
        });
    }
    rows.get_mut(picked).ok_or("no durations")?.selected = true;
    Ok(rows)
}

fn block(b: u64) -> Result<()> {
    let models = fit(&training(b)?)?;
    let base = 31_000_000 + 1000 * b;
    let full = fitted(&models, "full")?;
    let mut rows = Vec::new();
    for name in ["mean", "single", "no_action", "lag_impulse", "full"] {
        rows.extend(validate(
            name,
            Rule::Predict(fitted(&models, name)?, f64::abs),
            base + 200,
        )?);
    }
    for (name, rule) in [
        ("still", Rule::Predict(full, |dx| -dx.abs())),
        ("right", Rule::Predict(full, |dx| dx)),
        ("sign", Rule::Sign),
    ] {
        rows.extend(validate(name, rule, base + 200)?);
    }
    // All choices are frozen before opening the paired test starts.
    let first = base + 300;
    for row in &mut rows {
        row.test = (first..first + TEST)
            .map(|seed| play(row.rule, row.duration, seed))
            .collect::<Result<Vec<_>>>()?;
    }
    let reference = |name| {
        rows.iter()
            .find(|r| r.selected && r.name == name)
            .map(|r| &r.test)
            .ok_or("missing reference")
    };
    let lag = reference("lag_impulse")?;
    let sign = reference("sign")?;
    for row in &rows {
        let v = &row.validation;
        let t = total(&row.test);
        println!(
            "{b},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            row.name,
            row.duration,
            u8::from(row.selected),
            v.reward,
            v.goals,
            v.steps,
            v.decisions,
            v.predictions,
            t.reward,
            t.goals,
            t.steps,
            t.decisions,
            t.predictions,
            paired(&row.test, lag, first),
            paired(&row.test, sign, first),
        );
    }
    Ok(())
}

pub(super) fn run() -> Result<()> {
    println!(
        "block,method,duration,selected,validation_return,validation_goals,validation_steps,validation_decisions,validation_predictions,test_return,test_goals,test_steps,test_decisions,test_predictions,lag_wins,lag_losses,lag_worst_seed,lag_worst_delta,sign_wins,sign_losses,sign_worst_seed,sign_worst_delta"
    );
    (0..8).try_for_each(block)
}

#[test]
fn uninformative_forecasts_coast_and_ties_keep_the_shortest_duration() -> Result<()> {
    let model = Model::Mean([0.; 3]);
    let rows = validate("coast", Rule::Predict(&model, f64::abs), 31_000_500)?;
    for row in rows {
        assert_eq!(row.selected, row.duration == 1);
        let v = row.validation;
        assert_eq!(v.goals, 0);
        assert_eq!(v.steps, MountainCar::LIMIT * VALIDATION as usize);
        assert_eq!(v.decisions * row.duration, v.steps);
        assert_eq!(v.predictions, ORDER.len() * v.steps);
    }
    Ok(())
}

#[test]
fn selected_motion_can_lose_to_sign_and_longer_programs_can_time_out() -> Result<()> {
    let models = fit(&training(0)?)?;
    let full = Rule::Predict(fitted(&models, "full")?, f64::abs);
    let chosen = play(full, 2, 31_000_309)?;
    let simple = play(Rule::Sign, 1, 31_000_309)?;
    assert_eq!((chosen.reward, simple.reward), (-184., -123.));

    let models = fit(&training(3)?)?;
    let full = Rule::Predict(fitted(&models, "full")?, f64::abs);
    assert_eq!(play(full, 2, 31_003_334)?.goals, 1);
    assert_eq!(play(full, 8, 31_003_334)?.goals, 0);
    Ok(())
}
