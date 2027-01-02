//! Compare the same fixed policy on separate runners. Order results by lane, independently of worker completion.

use super::{Result, digest, ns};
use arbolearn::{
    rl::{
        Decision, Discrete, PerLane, Policy, Runner, RunnerPool, Transition, collect_batch,
        mdp::Empirical,
        planning::{FiniteModel, PlanError, Planner},
        state::RunnerState,
    },
    rng::Rng,
};
use arbolearn_envs::{FrozenLake, Task};
use serde_json::{Value, json};
use std::{sync::mpsc, thread, time::Instant};

type View = Discrete<usize, usize>;
type Lane = Runner<FrozenLake>;
type Rows = Vec<Transition<View, usize>>;
type Block = Vec<Rows>;
const PREPARE: usize = 32_768;
const PATHS: [&str; 4] = ["direct", "batch", "pool", "block"];

#[derive(Clone, Copy)]
struct Behavior<'a>(Option<&'a FiniteModel>);

impl Policy<View> for Behavior<'_> {
    type Action = usize;
    type Info = ();
    type Error = PlanError;
    fn act(
        &mut self,
        obs: &View,
        rng: &mut Rng,
    ) -> std::result::Result<Decision<usize>, PlanError> {
        let action = if let Some(model) = self.0 {
            Planner::new(model, 32).recurrent().act(obs, rng)?.action
        } else {
            obs.actions[rng.index(obs.actions.len()).ok_or(PlanError::NoAction)?]
        };
        Ok(Decision::new(action))
    }
}

fn fit(seed: u64, count: usize) -> Result<Option<FiniteModel>> {
    let mut empirical = Empirical::new(16, 4)?;
    let mut lane = FrozenLake::default().runner(seed);
    let mut seen = [false; 16];
    for _ in 0..count {
        let row = lane.step(&mut Behavior(None))?;
        seen[row.observation.state] = true;
        seen[row.next.observation.state] = true;
        empirical.observe(&row)?;
    }
    if !seen.into_iter().all(|s| s) || empirical.missing().next().is_some() {
        return Ok(None);
    }
    Ok(Some(FiniteModel::new(&empirical.snapshot(0)?, 0.95, None)?))
}

#[derive(Debug, PartialEq)]
struct Stream {
    first: Block,
    second: Block,
    states: Vec<RunnerState<View>>,
}

impl Stream {
    fn encode(&self) -> Vec<u8> {
        fn view(bytes: &mut Vec<u8>, obs: &View) {
            bytes.extend_from_slice(&(obs.state as u64).to_le_bytes());
            bytes.extend_from_slice(&(obs.actions.len() as u64).to_le_bytes());
            for &a in &obs.actions {
                bytes.extend_from_slice(&(a as u64).to_le_bytes());
            }
        }
        let mut out = Vec::new();
        for block in [&self.first, &self.second] {
            for lane in block {
                out.extend_from_slice(&(lane.len() as u64).to_le_bytes());
                for row in lane {
                    view(&mut out, &row.observation);
                    out.extend_from_slice(&(row.action as u64).to_le_bytes());
                    view(&mut out, &row.next.observation);
                    out.extend_from_slice(&row.next.reward.to_le_bytes());
                    out.extend_from_slice(&row.next.discount.to_le_bytes());
                    out.push(row.next.end as u8);
                }
            }
        }
        for state in &self.states {
            out.push(u8::from(state.observation.is_some()));
            if let Some(obs) = &state.observation {
                view(&mut out, obs);
            }
            out.extend_from_slice(&(state.elapsed as u64).to_le_bytes());
            out.extend_from_slice(&(state.time_limit.map_or(0, |n| n.get()) as u64).to_le_bytes());
            out.push(u8::from(state.reset_policy));
            for word in state
                .resets
                .into_iter()
                .chain(state.dynamics)
                .chain(state.actions)
            {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }
}

fn rollout(lane: &mut Lane, mut behavior: Behavior<'_>, steps: usize) -> Result<Rows> {
    (0..steps).map(|_| Ok(lane.step(&mut behavior)?)).collect()
}

fn parallel(
    runners: Vec<Lane>,
    behavior: Behavior<'_>,
    steps: usize,
) -> Result<(Vec<Lane>, Block, Block, u64)> {
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for mut lane in runners {
            let (go, commands) = mpsc::channel::<()>();
            let (send, receive) = mpsc::channel();
            let handle = thread::Builder::new().spawn_scoped(scope, move || {
                for () in commands {
                    let rows = rollout(&mut lane, behavior, steps).map_err(|e| e.to_string());
                    if send.send(rows).is_err() {
                        break;
                    }
                }
                lane
            })?;
            workers.push((go, receive, handle));
        }
        let run = || -> Result<Block> {
            for (send, _, _) in &workers {
                send.send(())?;
            }
            workers.iter().map(|(_, rx, _)| Ok(rx.recv()??)).collect()
        };
        let first = run()?;
        let start = Instant::now();
        let second = run()?;
        let steady = ns(start);
        let runners = workers
            .into_iter()
            .map(|(send, _, handle)| {
                drop(send);
                handle.join().map_err(|_| "collection worker panicked")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((runners, first, second, steady))
    })
}

fn timed(seed: u64, steps: usize, behavior: Behavior<'_>, path: &str) -> Result<(Value, Stream)> {
    let start = Instant::now();
    let mut lanes = vec![
        FrozenLake::default().runner(seed + 3_000_000_000),
        FrozenLake::default().runner(seed + 4_000_000_000),
    ];
    let (lanes, first, second, steady) = match path {
        "direct" => {
            let mut run = || {
                lanes
                    .iter_mut()
                    .map(|lane| rollout(lane, behavior, steps))
                    .collect::<Result<Block>>()
            };
            let first = run()?;
            let ready = Instant::now();
            let second = run()?;
            (lanes, first, second, ns(ready))
        }
        "batch" => {
            let mut batch = PerLane::new(|_| behavior);
            let (mut first, mut second) = (Vec::new(), Vec::new());
            collect_batch(&mut lanes, &mut batch, steps, &mut first)?;
            let ready = Instant::now();
            collect_batch(&mut lanes, &mut batch, steps, &mut second)?;
            (lanes, first, second, ns(ready))
        }
        "pool" => {
            let mut batch = PerLane::new(|_| behavior);
            let mut pool = RunnerPool::new(lanes)?;
            let (mut first, mut second) = (Vec::new(), Vec::new());
            pool.collect(&mut batch, steps, &mut first)?;
            let ready = Instant::now();
            pool.collect(&mut batch, steps, &mut second)?;
            let steady = ns(ready);
            let lanes = pool
                .into_runners()
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| "pool worker panicked")?;
            (lanes, first, second, steady)
        }
        "block" => parallel(lanes, behavior, steps)?,
        _ => return Err("unknown collection method".into()),
    };
    let total = ns(start);
    let elapsed = total - steady;
    let states = lanes.iter().map(Runner::state).collect();
    Ok((
        json!({"path":path,"elapsed":elapsed,"steady":steady,"total":total}),
        Stream {
            first,
            second,
            states,
        },
    ))
}

pub(super) fn profile(seed: u64, trial: usize, search: bool) -> Result<Value> {
    let start = Instant::now();
    let model = if search { fit(seed, PREPARE)? } else { None };
    let calibration = if search { ns(start) } else { 0 };
    let horizon = if search { 512 } else { 4096 };
    let paths = [0, 1, 3, 2].map(|i| PATHS[(i + trial) % PATHS.len()]);
    let mut timings = Vec::new();
    let mut reference = None;
    for path in paths {
        let (timing, stream) = timed(seed, horizon, Behavior(model.as_ref()), path)?;
        for block in [&stream.first, &stream.second] {
            if block.len() != 2 || !block.iter().all(|lane| lane.len() == horizon) {
                return Err("incomplete collection".into());
            }
        }
        let stream = stream.encode();
        if let Some(expected) = &reference {
            if &stream != expected {
                return Err("collection mismatch".into());
            }
        } else {
            reference = Some(stream);
        }
        timings.push(timing);
    }
    let stream = reference.ok_or("missing reference")?;
    let hash = digest(&stream)?;
    Ok(
        json!({"kind":"collect","seed":seed,"trial":trial,"search":search,"horizon":horizon,"stream":hash,
        "calibration_ns":calibration,"fallback":search && model.is_none(),"timings":timings}),
    )
}

#[test]
fn incomplete_coverage_and_long_seeds_reuse_lane_streams() -> Result<()> {
    assert!(fit(57, 1)?.is_none());
    let seed = 991_000_000;
    let model = fit(seed, PREPARE)?.ok_or("incomplete test lake")?;
    for behavior in [Behavior(None), Behavior(Some(&model))] {
        let (_, expected) = timed(seed, 16, behavior, "direct")?;
        for path in &PATHS[1..] {
            assert_eq!(timed(seed, 16, behavior, path)?.1, expected);
        }
    }
    Ok(())
}
