//! Compare two teachers on a fixed replay, with identical batches, seeds, and search budgets.

use super::{
    GameEnv, Mlp, Planes, Planner, PolicyValue, ReplayConfig, ReplayTrainer, Result, Rng, Runner,
    TicTacToe, default_device, positions, score, start,
};
use arbolearn::rl::Decision;
use arbolearn::rl::planning::Position;
use arbolearn::search::Noise;
use arbolearn_burn::planning::Prediction;

type Board = Position<TicTacToe>;
type Record = (u64, Board);
type Student = PolicyValue<Mlp, Planes>;
type Teacher = Planner<Prediction<Mlp, Planes>, u8>;
const ROWS: usize = 2048;
const BATCH: usize = 64;
const UPDATES: usize = 384;

// Only the positions are needed. Uniform behavior can play moves the teacher would never select.
fn dataset(seed: u64) -> Result<ReplayTrainer<Record>> {
    let mut runner = Runner::new(GameEnv::new(start), seed);
    let mut random = |obs: &Board, rng: &mut Rng| {
        let action = rng
            .index(obs.actions.len())
            .and_then(|i| obs.actions.get(i))
            .ok_or("empty decision")?;
        Ok::<_, &'static str>(Decision::new(*action))
    };
    let mut replay = ReplayTrainer::new(ReplayConfig::offline(ROWS, UPDATES, BATCH)?, seed + 1)?;
    for i in 0..ROWS {
        let row = runner.step(&mut random)?;
        replay.push((i as u64, row.observation));
    }
    Ok(replay)
}

fn teacher(student: &Student) -> Teacher {
    let mut planner = Planner::new(student.evaluator(), 12);
    planner.packet = 3;
    planner.spec.noise = Noise::Zero;
    planner
}

fn train(
    replay: &mut ReplayTrainer<Record>,
    teacher: &mut Teacher,
    student: &mut Student,
) -> Result<()> {
    replay
        .update_reanalyzed(
            teacher,
            |(seed, obs)| (*seed, obs),
            |records, decisions| {
                let observations = records.iter().map(|(_, obs)| obs).collect::<Vec<_>>();
                student.update_decisions(&observations, decisions)
            },
        )?
        .ok_or("expected a pending update")?;
    Ok(())
}

fn experiment(seed: u64) -> Result<()> {
    let device = default_device();
    let model = Mlp::new(19, 64, 11, &device, seed)?;
    let mut fixed = PolicyValue::new(model.clone(), Planes, &device, 0.003)?;
    let mut refreshed = PolicyValue::new(model, Planes, &device, 0.003)?;
    let mut first = dataset(seed + 1)?;
    let mut second = first.clone();
    let mut initial = teacher(&fixed);
    let boards = positions();
    let (before, total) = score(&fixed, &boards)?;
    for _ in 0..UPDATES {
        // Repeat even the frozen teacher's searches to keep the amount of computation equal.
        train(&mut first, &mut initial, &mut fixed)?;
        train(&mut second, &mut teacher(&refreshed), &mut refreshed)?;
    }
    if first.state() != second.state() || first.pending() != 0 {
        return Err("mismatched sampling schedule".into());
    }
    let (frozen, _) = score(&fixed, &boards)?;
    let (current, _) = score(&refreshed, &boards)?;
    println!(
        "Seed {seed}, {ROWS} recorded positions, {UPDATES} updates of {BATCH}, best moves on {total} unseen boards, initial {before}, frozen {frozen}, refreshed {current}."
    );
    Ok(())
}

pub(super) fn run() -> Result<()> {
    for seed in [17, 61, 105] {
        experiment(seed)?;
    }
    Ok(())
}
