//! Isolated tests nested in the existing CPU cursor to observe the private optimizer and replay.

use super::{
    CpuRun, DecisionLoss, DecisionPlan, Error, Losses, MlpSchedule, MlpWeights, Rule, Shape,
};
use crate::{Mlp, default_device};
use cache::Index;
use checkpoint::{Actor, Job};
use problem::{Problem, Task};
use serde::{Deserialize, Serialize};
use std::{
    io::Write,
    process::{Command, Stdio},
    time::Instant,
};

#[allow(
    dead_code,
    reason = "the separate history study also uses other averaging schedules"
)]
mod average;
mod cache;
mod checkpoint;
mod collect;
#[allow(
    dead_code,
    reason = "reuse the original control generator without its offline evaluator"
)]
mod problem;
mod profile;
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PERIOD: usize = 28;
const TASKS: [Task; 3] = [Task::Cliff, Task::Lake, Task::Inventory];

#[derive(Clone, Copy, Serialize, PartialEq)]
enum Method {
    Dqn,
    Double,
}

#[derive(Clone, Copy, Serialize)]
struct Spec {
    task: Task,
    batch: usize,
    steps: usize,
    method: Method,
    seed: u64,
    gamma: f64,
    rate: f64,
    sync: u64,
}

#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
struct Case {
    task: Task,
    seed: u64,
    steps: usize,
}

impl Case {
    fn data(self) -> Result<Problem> {
        if self.steps == 0 || !self.steps.is_multiple_of(12) {
            return Err("invalid snapshot spacing".into());
        }
        Problem::new(Spec {
            task: self.task,
            batch: match self.task {
                Task::Cliff => 148,
                Task::Lake => 44,
                Task::Inventory => 55,
            },
            steps: self.steps,
            method: Method::Double,
            seed: self.seed,
            gamma: 0.95,
            rate: 0.004,
            sync: PERIOD as u64,
        })
    }
}

fn schedule(data: &Problem) -> Result<MlpSchedule> {
    let mut replay = MlpSchedule::new(data.input_width(), data.output_width(), data.config())?;
    for chunk in data.rows()?.chunks_exact(data.spec.batch) {
        replay.push(&chunk.iter().collect::<Vec<_>>())?;
    }
    Ok(replay)
}

fn initial(data: &Problem, k: usize) -> Result<MlpWeights> {
    let seed = data.spec.seed + (k as u64 + 1) * 1_000_000_000;
    Ok(Mlp::new(
        data.input_width(),
        127,
        data.output_width(),
        &default_device(),
        seed,
    )?
    .export()?)
}

fn objective(k: usize) -> DecisionLoss {
    if k == 0 {
        DecisionLoss::Huber
    } else {
        DecisionLoss::Ranking
    }
}

// The digest utility stays outside every measured fit and collection interval.
fn digest(input: &[u8]) -> Result<String> {
    let mut proc = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let write = proc.stdin.take().ok_or("no digest input")?.write_all(input);
    let output = proc.wait_with_output()?;
    write?;
    if !output.status.success() {
        return Err("digest failed".into());
    }
    let hex = std::str::from_utf8(&output.stdout)?
        .split_whitespace()
        .next()
        .ok_or("missing digest")?;
    if hex.len() != 64 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid digest".into());
    }
    Ok(hex.into())
}

fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}
