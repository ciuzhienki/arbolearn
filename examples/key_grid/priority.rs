//! Hold the experience fixed and change the allocation of replay draws.

use super::grid::{self, GAMMA, Move, Position, Table, View};
use arbolearn::rl::Transition;
use arbolearn::rl::control::Error;
use arbolearn::rl::training::{PrioritizedTrainer, ReplayConfig, ReplayTrainer};
use arbolearn::root::Rule;
use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroU64;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Row = Transition<View, Move>;

const BATCH: usize = 16;
const DRAWS: [usize; 10] = [128, 256, 512, 768, 1024, 1280, 1536, 2048, 4096, 8192];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sampling {
    Uniform,
    Residual,
    Predecessors,
    Largest,
}

// Store each reachable transition once. Neither the learner nor the
// replay priority calculation needs to call the environment again.
fn collect() -> Result<Vec<Row>> {
    let mut open = VecDeque::from([Position::default()]);
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    while let Some(state) = open.pop_front() {
        if !seen.insert(state) {
            continue;
        }
        let view = state.view();
        for &action in &view.actions {
            let next = state.simulate(action)?;
            if !next.end.done() {
                open.push_back(next.observation.state);
            }
            rows.push(Transition {
                observation: view.clone(),
                action,
                info: (),
                next,
            });
        }
    }
    Ok(rows)
}

// The ceiling keeps α sqrt(1 / (N p)) at most one for α = 1/4.
fn priority(delta: f64) -> NonZeroU64 {
    let n = 1 + (8. * delta.abs()).round().min(15.) as u64;
    NonZeroU64::new(n).unwrap_or(NonZeroU64::MIN)
}

#[derive(Clone, Copy, Default)]
struct Score {
    reward: f64,
    timeouts: usize,
    rms: f64,
    draws: usize,
    refreshes: usize,
    train: Duration,
}

fn trial(
    rows: &[Row],
    seed: u64,
    rule: Sampling,
    correct: bool,
    initial: NonZeroU64,
    charge: bool,
) -> Result<Vec<Score>> {
    let config =
        ReplayConfig::offline(rows.len(), DRAWS.last().ok_or("no budgets")? / BATCH, BATCH)?;
    let mut trainer = PrioritizedTrainer::new(config, seed)?;
    let mut uniform = ReplayTrainer::new(config, seed)?;
    let mut table = Table::default();
    let mut predecessors: HashMap<Position, Vec<usize>> = HashMap::new();
    for (i, row) in rows.iter().enumerate() {
        if matches!(rule, Sampling::Predecessors | Sampling::Largest)
            && row.next.backup(GAMMA).discount != 0.
        {
            predecessors
                .entry(row.next.observation.state)
                .or_default()
                .push(i);
        }
        if rule == Sampling::Uniform {
            uniform.push(row);
        } else {
            trainer.push(row, initial);
        }
    }
    let mut results = Vec::new();
    let mut refreshes = 0;
    let mut elapsed = Duration::ZERO;
    let mut affected = Vec::new();
    // Reserve space for one entire batch and its possible refreshes.
    // Unused space carries forward to the next checkpoint.
    let reserve = match rule {
        Sampling::Predecessors => predecessors.values().map(Vec::len).sum(),
        Sampling::Largest => predecessors.values().map(Vec::len).max().unwrap_or(0),
        _ => 0,
    };
    for draws in DRAWS {
        let start = Instant::now();
        let count = draws / BATCH;
        let mut learner = table.learner(0.25, GAMMA, Rule::GREEDY)?;
        if rule == Sampling::Uniform {
            while uniform.completed() < count as u64 {
                uniform
                    .update(&mut |batch: &[&&Row]| {
                        learner.update_weighted(batch.iter().map(|&&row| (row, 1.)))
                    })?
                    .ok_or("missing uniform batch")?;
            }
        }
        while rule != Sampling::Uniform && trainer.completed() < count as u64 {
            if charge && (trainer.completed() as usize + 1) * BATCH + refreshes + reserve > draws {
                break;
            }
            affected.clear();
            trainer
                .update(|samples, next| {
                    let updates = learner.update_weighted(samples.iter().map(|s| {
                        let factor = if correct { s.uniform_weight.sqrt() } else { 1. };
                        (*s.row, factor)
                    }))?;
                    let mut largest = 0.;
                    for ((step, slot), sample) in updates.iter().zip(next).zip(samples) {
                        *slot = priority(step.target - step.after);
                        let magnitude = (step.before - step.after).abs();
                        if rule == Sampling::Residual || magnitude <= largest {
                            continue;
                        }
                        if rule == Sampling::Largest {
                            // Revisit predecessors of at most one state per batch.
                            affected.clear();
                            largest = magnitude;
                        }
                        if let Some(indices) = predecessors.get(&sample.row.observation.state) {
                            affected.extend_from_slice(indices);
                        }
                    }
                    Ok::<_, Error>(())
                })?
                .ok_or("missing scheduled batch")?;
            // Feedback for one changed successor can affect several recorded
            // actions. Read each predecessor at most once per completed batch.
            affected.sort_unstable();
            affected.dedup();
            for &i in &affected {
                let delta = learner.td_error(rows.get(i).ok_or("unknown predecessor")?)?;
                trainer
                    .set_priority(i, priority(delta))
                    .ok_or("missing row")?;
                refreshes += 1;
            }
        }
        elapsed += start.elapsed();
        let mut squared = 0.;
        for row in rows {
            squared += learner.td_error(row)?.powi(2);
        }
        let evaluation = grid::score(&table)?;
        results.push(Score {
            reward: evaluation.mean_reward(),
            timeouts: evaluation.truncated(),
            rms: (squared / rows.len() as f64).sqrt(),
            draws: (trainer.completed() + uniform.completed()) as usize * BATCH,
            refreshes,
            train: elapsed,
        });
    }
    Ok(results)
}

pub(super) fn study(confirm: bool) -> Result<()> {
    let rows = collect()?;
    let (seeds, mut variants) = if confirm {
        (
            92100..92164,
            vec![
                (Sampling::Uniform, false, 1),
                (Sampling::Residual, false, 16),
                (Sampling::Largest, false, 1),
                (Sampling::Largest, false, 16),
                (Sampling::Predecessors, false, 16),
            ],
        )
    } else {
        let mut tests = vec![(Sampling::Uniform, false, 1)];
        for initial in [1, 16] {
            for rule in [
                Sampling::Residual,
                Sampling::Predecessors,
                Sampling::Largest,
            ] {
                for correct in [false, true] {
                    tests.push((rule, correct, initial));
                }
            }
        }
        (87100..87132, tests)
    };
    println!(
        "transitions={} batch={BATCH} alpha=0.25 charge={confirm}",
        rows.len()
    );
    for seed in seeds {
        for &(rule, correct, initial) in &variants {
            let mass = NonZeroU64::new(initial).ok_or("zero initial mass")?;
            let scores = trial(&rows, seed, rule, correct, mass, confirm)?;
            for (budget, s) in DRAWS.into_iter().zip(scores) {
                println!(
                    "seed={seed} initial={initial} rule={rule:?} correction={correct} budget={budget} draws={} reward={:.4} timeouts={} residual={:.8} refreshes={} ms={:.4}",
                    s.draws,
                    s.reward,
                    s.timeouts,
                    s.rms,
                    s.refreshes,
                    s.train.as_secs_f64() * 1000.
                );
            }
        }
        variants.rotate_left(1);
    }
    Ok(())
}

#[test]
fn draws_and_predecessor_checks_have_separate_budgets() -> Result<()> {
    let rows = collect()?;
    for rule in [
        Sampling::Uniform,
        Sampling::Residual,
        Sampling::Predecessors,
        Sampling::Largest,
    ] {
        let results = trial(&rows, 5698, rule, true, NonZeroU64::MIN, false)?;
        let capped = trial(&rows, 5698, rule, true, NonZeroU64::MIN, true)?;
        for ((free, paid), budget) in results.iter().zip(capped).zip(DRAWS) {
            assert_eq!(free.draws, budget);
            assert!(paid.draws + paid.refreshes <= budget);
            assert!(paid.draws > 0);
        }
        assert_eq!(results.len(), DRAWS.len());
        let last = results.last().ok_or("no scores")?;
        assert_eq!(
            last.refreshes > 0,
            matches!(rule, Sampling::Predecessors | Sampling::Largest)
        );
        assert!(last.rms < results.first().ok_or("no initial score")?.rms);
        assert_eq!(last.timeouts, 0);
        assert_eq!(last.reward, 0.);
    }
    Ok(())
}

#[test]
fn predecessor_refresh_follows_the_backup_at_a_time_limit() -> Result<()> {
    let start = Position {
        x: 3,
        y: 1,
        key: true,
    };
    let mut first = Row {
        observation: start.view(),
        action: Move(0, -1),
        next: start.simulate(Move(0, -1))?,
        info: (),
    };
    first.next.end = arbolearn::rl::End::Truncated;
    let finish = Row {
        observation: first.next.observation.clone(),
        action: Move(1, 0),
        next: first.next.observation.state.simulate(Move(1, 0))?,
        info: (),
    };
    for live in [true, false] {
        if !live {
            first.next.discount = 0.;
            first.next.observation.actions.clear();
        }
        let rows = [first.clone(), finish.clone()];
        let results = trial(
            &rows,
            5698,
            Sampling::Predecessors,
            false,
            NonZeroU64::MIN,
            false,
        )?;
        let last = results.last().ok_or("no scores")?;
        assert_eq!(last.refreshes > 0, live);
        assert!(last.rms < 1e-10);
    }
    Ok(())
}
