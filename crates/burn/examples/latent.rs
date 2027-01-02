//! Learn a recurrent state from the same delayed cue episodes as a fixed history. Only the payoff of the chosen side supplies a label for the final decision.

#[path = "../../../examples/common/cue.rs"]
mod cue;
use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::latent::{Greedy, State, Weights};
use arbolearn::rl::planning::{OneStep, Planner};
use arbolearn::rl::{
    Decision, Discrete, Env, EnvExt, Policy, Replay, Runner, Transition, evaluate,
};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;
use arbolearn_burn::default_device;
use arbolearn_burn::latent::{Sample, Shape, Target, Trainer};
use cue::{Action, Light, Screen};
use std::num::{NonZeroU32, NonZeroUsize};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Table = QTable<Vec<Screen>, usize>;
type View = Discrete<Screen, usize>;
type Buffer = Replay<Sample<Screen>>;
const WINDOW: usize = 5;
const TEST: usize = 256;
const TEST_SEED: u64 = 7019;

impl AsRef<[f32]> for Screen {
    fn as_ref(&self) -> &[f32] {
        match self {
            Self::Flash(false) => &[-1., 0., 0.],
            Self::Flash(true) => &[1., 0., 0.],
            Self::Blank => &[0., 1., 0.],
            Self::Choose => &[0., 0., 1.],
            Self::Finished => &[0.; 3],
        }
    }
}

// Slot zero waits. Slots one and two choose left and right.
fn task(
    blanks: usize,
) -> impl Env<Observation = View, Action = usize, Reward = f64, Error = &'static str> {
    Light::new(blanks)
        .map_action(|&i: &usize| {
            if i == 0 {
                Action::Wait
            } else {
                Action::Choose(i == 2)
            }
        })
        .map_observation(|screen| {
            let legal = match screen {
                Screen::Flash(_) | Screen::Blank => vec![0],
                Screen::Choose => vec![1, 2],
                Screen::Finished => Vec::new(),
            };
            Discrete::new(screen, legal)
        })
}

// Exactly one side pays one. A failed push therefore identifies the other side.
// The observed action and outcome remain intact, including on mistakes.
fn record(seed: u64) -> Result<Buffer> {
    let mut buffer = Replay::new(NonZeroUsize::new(96 * WINDOW).ok_or("empty buffer")?);
    for blanks in 1..=3 {
        let mut runner = Runner::new(task(blanks), seed + blanks as u64);
        let mut random = |obs: &View, rng: &mut Rng| {
            let index = rng.index(obs.actions.len()).ok_or("empty mask")?;
            let slot = obs.actions.get(index).ok_or("invalid index")?;
            Ok::<_, &'static str>(Decision::new(*slot))
        };
        for _ in 0..32 * (blanks + 2) {
            let row = runner.step(&mut random)?;
            let target = if row.next.end.done() && row.next.reward == 0. {
                3 - row.action
            } else {
                row.action
            };
            let policy = (0..3).map(|i| f64::from(i == target)).collect();
            buffer.push(Transition {
                observation: row.observation,
                action: row.action,
                info: Target { policy, value: 1. },
                next: row.next,
            });
        }
    }
    Ok(buffer)
}

fn explicit(rows: &Buffer) -> Result<Table> {
    let mut table = Table::default();
    for start in 0..rows.len() {
        let seq = rows
            .sequence(start, WINDOW - 1, NonZeroUsize::MIN)
            .ok_or("no sequence")?;
        let row = seq.steps().next().ok_or("missing step")?;
        if !row.next.end.done() {
            continue;
        }
        let mut history = seq
            .history()
            .map(|r| r.observation.state)
            .collect::<Vec<_>>();
        history.push(row.observation.state);
        let first = *history.first().ok_or("missing cue")?;
        let mut frames = vec![first; WINDOW - history.len()];
        frames.extend(history);
        for &a in &row.observation.actions {
            table.set(
                frames.clone(),
                a,
                *row.info.policy.get(a).ok_or("missing target")?,
            )?;
        }
    }
    Ok(table)
}

#[derive(Clone, Copy)]
enum Delays {
    Original,
    Regular,
    Varied,
}

impl Delays {
    fn repeats(self, pair: usize) -> usize {
        match self {
            Self::Original => 0,
            Self::Regular => 4,
            // Each consecutive pair sums to eight. The last entry is the mean.
            Self::Varied => [0, 8, 3, 5, 2, 6, 1, 7, 4]
                .get(pair % 9)
                .copied()
                .unwrap_or(4),
        }
    }

    fn max(self) -> usize {
        match self {
            Self::Original => 0,
            Self::Regular => 4,
            Self::Varied => 8,
        }
    }
}

// The task admits arbitrary blank delays. Repeat only an observed zero-reward wait between two blanks. Starts still index original rows.
fn stretch(rows: &Buffer, delays: Delays) -> Result<(Buffer, Vec<usize>)> {
    let mut pairs = 0;
    let capacity = NonZeroUsize::new(rows.len() * (1 + delays.max())).ok_or("empty replay")?;
    let mut expanded = Replay::new(capacity);
    let mut starts = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        if row.observation.state == Screen::Blank
            && row.next.observation == row.observation
            && row.action == 0
            && row.next.reward == 0.
            && row.next.continuation() == 1.
        {
            for _ in 0..delays.repeats(pairs) {
                expanded.push(row.clone());
            }
            pairs += 1;
        }
        starts.push(expanded.len());
        expanded.push(row.clone());
    }
    Ok((expanded, starts))
}

fn train(rows: &Buffer, seed: u64, shape: Shape, delays: Delays) -> Result<Weights> {
    let (buffer, starts) = stretch(rows, delays)?;
    let mut trainer = Trainer::new(shape, &default_device(), 0.015, seed)?;
    let mut rng = Rng::new(seed + 2000);
    let mut loss = 0.;
    for _ in 0..128 {
        let sequences = (0..48)
            .map(|_| {
                let index = *starts.get(rng.index(starts.len())?)?;
                buffer.sequence(index, WINDOW - 1 + 2 * delays.max(), NonZeroUsize::new(3)?)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("missing samples")?;
        let batch = sequences.iter().collect::<Vec<_>>();
        loss = trainer.update(&batch)?;
    }
    eprintln!(
        "Seed {seed}, {} recorded transitions, final loss {loss:.6}",
        rows.len()
    );
    Ok(trainer.snapshot()?)
}

fn evaluate_policies(blanks: usize, explicit: &Table, model: &Weights) -> Result<[f64; 4]> {
    let limit = blanks + 2;
    let stack = task(blanks)
        .stack(NonZeroUsize::new(WINDOW).ok_or("no history")?)
        .map_observation(|frames| {
            let legal = frames.last().map(|r| r.actions.clone()).unwrap_or_default();
            Discrete::new(
                frames.into_iter().map(|r| r.state).collect::<Vec<_>>(),
                legal,
            )
        });
    let fixed = evaluate(
        stack,
        &mut explicit.policy(EpsilonGreedy::GREEDY),
        TEST_SEED,
        TEST,
        limit,
    )?;
    let env = || model.environment(task(blanks));
    let direct = evaluate(env(), &mut Greedy, TEST_SEED, TEST, limit)?;
    let mut dynamics = model.model(1.)?;
    let one = evaluate(
        env(),
        &mut OneStep::new(&mut dynamics),
        TEST_SEED,
        TEST,
        limit,
    )?;
    let mut planner = Planner::new(dynamics, 8);
    planner.spec.noise = Noise::Zero;
    // At a real choice both actions end the episode. A one-step horizon checks the learned outcomes.
    let mut policy = planner.recurrent().with_horizon(NonZeroU32::MIN);
    let search = evaluate(env(), &mut policy, TEST_SEED, TEST, limit)?;
    Ok([fixed, direct, one, search].map(|r| r.mean_reward()))
}

// Compare both possible histories before any search. The choice screen itself is identical.
fn choice(model: &Weights, right: bool, blanks: usize) -> Result<State> {
    let mut h = model.encode(Screen::Flash(right).as_ref(), None)?;
    for _ in 0..blanks {
        h = model.encode(Screen::Blank.as_ref(), Some((&h, 0, 0.)))?;
    }
    Ok(model.encode(Screen::Choose.as_ref(), Some((&h, 0, 0.)))?)
}

fn separation(model: &Weights, blanks: usize) -> Result<(f64, f32, f32)> {
    let left = choice(model, false, blanks)?;
    let right = choice(model, true, blanks)?;
    let distance = left
        .hidden()
        .iter()
        .zip(right.hidden())
        .map(|(&x, &y)| f64::from(x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let p = |h: &State| -> Result<f32> {
        Ok(*h.policy(&[1, 2])?.last().ok_or("no right probability")?)
    };
    Ok((distance, p(&left)?, p(&right)?))
}

// At each delay test both possible histories, so a rare cue can never inflate accuracy.
fn sweep(model: &Weights, seed: u64, name: &str) -> Result<()> {
    let mut dynamics = model.model(1.)?;
    let mut one = OneStep::new(&mut dynamics);
    let mut rng = Rng::new(0);
    for blanks in 1..=64 {
        let mut direct = 0;
        let mut backup = 0;
        for right in [false, true] {
            let state = choice(model, right, blanks)?;
            let obs = Discrete::new(state, [1, 2]);
            let expected = 1 + usize::from(right);
            direct += usize::from(Greedy.act(&obs, &mut rng)?.action == expected);
            backup += usize::from(one.act(&obs, &mut rng)?.action == expected);
        }
        println!("{seed},{name},{blanks},{direct},{backup}");
    }
    Ok(())
}

fn export() -> Result<()> {
    let shape = Shape::gated(3, 16, 3)?;
    let w = train(&record(170)?, 17, shape, Delays::Regular)?;
    println!(
        "{}",
        serde_json::json!({
            "features":shape.features(),"hidden":shape.hidden(),
            "actions":shape.actions(),"gated":shape.has_gate(),"data":w.parameters()
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let arg = std::env::args().nth(1);
    let scan = arg.as_deref() == Some("--sweep");
    let seeds: &[u64] = match arg.as_deref() {
        None => &[17],
        Some("--confirm") => &[113, 131, 149, 163, 179],
        Some("--held-out" | "--sweep") => &[239, 251, 269, 283, 307, 317, 337, 347, 353, 379],
        Some("--export") => return export(),
        _ => return Err("usage: latent [--confirm|--held-out|--sweep|--export]".into()),
    };
    if scan {
        println!("seed,encoder,blanks,policy,backup");
    }
    for &seed in seeds {
        let rows = record(seed * 10)?;
        let table = explicit(&rows)?;
        let plain = Shape::new(3, 16, 3)?;
        let gated = Shape::gated(3, 16, 3)?;
        for (name, shape, delays) in [
            ("plain", plain, Delays::Original),
            ("gated", gated, Delays::Original),
            ("extended", plain, Delays::Regular),
            ("both", gated, Delays::Regular),
            ("varied", plain, Delays::Varied),
            ("gated-varied", gated, Delays::Varied),
        ] {
            if !scan && matches!(delays, Delays::Varied) {
                continue;
            }
            let model = train(&rows, seed, shape, delays)?;
            if scan {
                sweep(&model, seed, name)?;
                continue;
            }
            for blanks in [1, 3, 7, 15, 31] {
                let [fixed, direct, one, search] = evaluate_policies(blanks, &table, &model)?;
                let (distance, left, right) = separation(&model, blanks)?;
                println!(
                    "{name}, {blanks} blanks, {TEST} episodes, stack {fixed:.4}, direct {direct:.4}, one step {one:.4}, search {search:.4}, distance {distance:.5}, right probability after left {left:.5}, after right {right:.5}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn longer_histories_keep_every_original_label_and_action() -> Result<()> {
    let recorded = record(31)?;
    let (expanded, starts) = stretch(&recorded, Delays::Regular)?;
    let (varied, _) = stretch(&recorded, Delays::Varied)?;
    assert_eq!(varied.len(), expanded.len());
    assert_eq!(starts.len(), recorded.len());
    assert_eq!(expanded.len(), recorded.len() + 4 * 32 * 3);
    let mut done = 0;
    for (row, index) in recorded.iter().zip(starts) {
        let seq = expanded
            .sequence(index, 64, NonZeroUsize::MIN)
            .ok_or("missing start")?;
        assert_eq!(seq.steps().next(), Some(row));
        if row.next.end.done() {
            assert!([2, 7, 12].contains(&seq.history().len()));
            assert!(matches!(
                seq.history().next().map(|r| r.observation.state),
                Some(Screen::Flash(_))
            ));
            done += 1;
        }
    }
    assert_eq!(done, 96);
    Ok(())
}
