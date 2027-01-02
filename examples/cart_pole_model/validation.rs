//! Freeze each fitted planner and test budget increases on separate starts.
use super::*;
use arbolearn::root::Rule;
use arbolearn_validation::{PairedGate, Stop};
use std::{
    collections::{BTreeMap, VecDeque},
    num::NonZeroUsize,
};

const BUDGETS: [u32; 3] = [8, 16, 32];
const TRIALS: usize = 64;

struct Trial {
    guarded: u32,
    greedy: u32,
    early: u32,
    race_episodes: usize,
    race_steps: usize,
    race_visits: usize,
    stops: Vec<Stop>,
    scores: [f64; 6],
    steps: usize,
    visits: usize,
}

fn trial(seed: u64) -> Result<Trial> {
    let model = Forecast::fit(&collect(seed, 8192)?)?;
    let gate = PairedGate::new(0.0..=CartPole::LIMIT as f64, 0.05)?;
    let mut steps = 0;
    let mut visits = 0;
    let mut reference = BTreeMap::new();
    let decision = gate.select(BUDGETS, |&budget| {
        let report = model.score(CartPole::default(), Guided(budget), 101_003 + seed, TRIALS)?;
        let n = report.episodes().iter().map(|e| e.steps).sum::<usize>();
        reference.insert(budget, VecDeque::from(report.episodes().to_vec()));
        steps += n;
        visits += n * budget as usize;
        Ok::<_, Box<dyn std::error::Error>>(report)
    })?;
    let guarded = decision.selection.choice;
    // Compare with selecting the highest validation mean. Match the first-tie rule of select_by_return.
    let policy = decision.selection.targets_with(Rule::Argmax)?.policy;
    let greedy = BUDGETS
        .into_iter()
        .zip(policy)
        .find_map(|(k, (_, p))| (p > 0.).then_some(k))
        .ok_or("empty validation")?;
    let mut race_steps = 0;
    let mut race_visits = 0;
    let race = gate.race(
        BUDGETS,
        101_003 + seed,
        NonZeroUsize::new(TRIALS).ok_or("empty validation")?,
        |&budget, start| -> Result<f64> {
            let dynamics =
                Deterministic::new(GAMMA, |s, a| model.step(s, a), |obs| model.value(obs))?;
            let mut planner = Planner::new(dynamics, budget);
            planner.spec.noise = Noise::Zero;
            let row = start.evaluate(
                CartPole::default(),
                &mut planner.recurrent(),
                CartPole::LIMIT,
            )?;
            // The full run is only an experimental control. Never use unseen reference
            // scores in a decision. Check every requested episode after playing it.
            let check = reference
                .get_mut(&budget)
                .and_then(VecDeque::pop_front)
                .ok_or("extra trial")?;
            if check != row {
                return Err("different evaluation episode".into());
            }
            race_steps += row.steps;
            race_visits += row.steps * budget as usize;
            Ok(row.reward)
        },
    )?;
    let mut held_out = [0.; 3];
    for (score, k) in held_out.iter_mut().zip(BUDGETS) {
        *score = model
            .score(CartPole::default(), Guided(k), 809_983 + seed, TRIALS)?
            .mean_reward();
    }
    let read = |budget| {
        BUDGETS
            .into_iter()
            .zip(held_out)
            .find_map(|(k, x)| (k == budget).then_some(x))
            .ok_or("unknown budget")
    };
    let [a, b, c] = held_out;
    let scores = [a, b, c, read(greedy)?, read(guarded)?, read(race.choice)?];
    Ok(Trial {
        guarded,
        early: race.choice,
        race_episodes: race.episodes.iter().sum(),
        race_steps,
        race_visits,
        stops: race.contests.into_iter().map(|c| c.stop).collect(),
        greedy,
        scores,
        steps,
        visits,
    })
}

pub(super) fn run() -> Result<()> {
    study(30_000)?;
    study(40_000)
}

fn study(first: u64) -> Result<()> {
    let mut trials = Vec::new();
    for batch in 0..8 {
        std::thread::scope(|scope| -> Result<()> {
            let jobs = (0..4)
                .map(|i| {
                    let seed = first + 4 * batch + i;
                    scope.spawn(move || trial(seed).map_err(|e| e.to_string()))
                })
                .collect::<Vec<_>>();
            for job in jobs {
                let row = job.join().map_err(|_| "validation worker panicked")??;
                println!(
                    "Fit {}, mean pick {}, gated {}, racing {}, test {:.3?}",
                    first + trials.len() as u64,
                    row.greedy,
                    row.guarded,
                    row.early,
                    row.scores
                );
                trials.push(row);
            }
            Ok(())
        })?;
    }
    let n = trials.len() as f64;
    let count =
        |pick: fn(&Trial) -> u32| BUDGETS.map(|k| trials.iter().filter(|t| pick(t) == k).count());
    println!(
        "Validation per fit, {} starts per budget, {:.0} steps, {:.0} requested visits",
        TRIALS,
        trials.iter().map(|t| t.steps).sum::<usize>() as f64 / n,
        trials.iter().map(|t| t.visits).sum::<usize>() as f64 / n
    );
    println!(
        "Budgets {BUDGETS:?}, mean {:?}, gated {:?}",
        count(|t| t.greedy),
        count(|t| t.guarded)
    );
    let stops = [
        Stop::Promote,
        Stop::Decline,
        Stop::InsufficientBudget,
        Stop::Exhausted,
    ]
    .map(|reason| {
        trials
            .iter()
            .flat_map(|t| &t.stops)
            .filter(|s| **s == reason)
            .count()
    });
    println!(
        "Racing {:?}, {:.2} episodes, {:.0} steps, {:.0} requested visits, stops {stops:?}",
        count(|t| t.early),
        trials.iter().map(|t| t.race_episodes).sum::<usize>() as f64 / n,
        trials.iter().map(|t| t.race_steps).sum::<usize>() as f64 / n,
        trials.iter().map(|t| t.race_visits).sum::<usize>() as f64 / n,
    );
    for (index, name) in ["8", "16", "32", "Mean", "Gated", "Racing"]
        .into_iter()
        .enumerate()
    {
        let mut scores = Vec::new();
        let mut deltas = Vec::new();
        for trial in &trials {
            let [first, ..] = trial.scores;
            let score = *trial.scores.get(index).ok_or("missing test result")?;
            scores.push(score);
            deltas.push(score - first);
        }
        let (delta, sd) = mean_sd(&deltas);
        println!(
            "{name}, test {:.3}, gain {delta:+.3}, SE {:.3}, higher {}, lower {}",
            mean_sd(&scores).0,
            sd / n.sqrt(),
            deltas.iter().filter(|x| **x > 0.).count(),
            deltas.iter().filter(|x| **x < 0.).count()
        );
    }
    Ok(())
}
