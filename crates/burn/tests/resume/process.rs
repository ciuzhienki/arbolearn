//! A test application's file format. A fresh process produces the file, then
//! exits before the reader reconstructs anything. No live simulator is shared.
#[path = "parallel.rs"]
mod parallel;

use super::*;
use arbolearn::rl::control::Behavior;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{BufWriter, Write},
    process::Command,
};

// Keep float bits exact across JSON implementations. The cart always exposes
// the same three actions in the same order, even in its final observation.
type Reading = [u32; 2];

fn bits(view: View) -> Reading {
    assert_eq!(view.actions, [0, 1, 2]);
    view.state.map(f32::to_bits)
}

fn view(reading: Reading) -> View {
    View::new(reading.map(f32::from_bits), [0, 1, 2])
}

#[derive(Serialize, Deserialize)]
struct Experience {
    observation: Reading,
    action: usize,
    probability: u64,
    next: Reading,
    reward: u64,
    discount: u64,
    end: u8,
}

impl From<Row<[f32; 2]>> for Experience {
    fn from(row: Row<[f32; 2]>) -> Self {
        Self {
            observation: bits(row.observation),
            action: row.action,
            probability: row.info.probability.to_bits(),
            next: bits(row.next.observation),
            reward: row.next.reward.to_bits(),
            discount: row.next.discount.to_bits(),
            end: match row.next.end {
                End::Continuing => 0,
                End::Terminated => 1,
                End::Truncated => 2,
            },
        }
    }
}

impl Experience {
    fn row(self) -> Result<Row<[f32; 2]>> {
        Ok(Transition {
            observation: view(self.observation),
            action: self.action,
            info: Behavior {
                probability: f64::from_bits(self.probability),
            },
            next: Step {
                observation: view(self.next),
                reward: f64::from_bits(self.reward),
                discount: f64::from_bits(self.discount),
                end: match self.end {
                    0 => End::Continuing,
                    1 => End::Terminated,
                    2 => End::Truncated,
                    _ => return Err("unknown episode boundary".into()),
                },
            },
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Lane {
    cart: [u64; 3],
    observation: Option<Reading>,
    elapsed: usize,
    time_limit: Option<NonZeroUsize>,
    reset_policy: bool,
    resets: [u64; 4],
    dynamics: [u64; 4],
    actions: [u64; 4],
}

impl Lane {
    fn capture(env: CartState, runner: RunnerState<View>) -> Self {
        Self {
            cart: [env.position, env.velocity, env.wind].map(f64::to_bits),
            observation: runner.observation.map(bits),
            elapsed: runner.elapsed,
            time_limit: runner.time_limit,
            reset_policy: runner.reset_policy,
            resets: runner.resets,
            dynamics: runner.dynamics,
            actions: runner.actions,
        }
    }

    fn decode(self) -> (CartState, RunnerState<View>) {
        let [position, velocity, wind] = self.cart.map(f64::from_bits);
        (
            CartState {
                position,
                velocity,
                wind,
            },
            RunnerState {
                observation: self.observation.map(view),
                elapsed: self.elapsed,
                time_limit: self.time_limit,
                reset_policy: self.reset_policy,
                resets: self.resets,
                dynamics: self.dynamics,
                actions: self.actions,
            },
        )
    }
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    #[serde(flatten)]
    lane: Lane,
    sampling: [u64; 4],
    config: [usize; 5],
    seen: u64,
    completed: u64,
    pending: u64,
    remaining: usize,
    rows: Vec<Experience>,
    learner: Vec<u8>,
}

impl From<Saved> for Snapshot {
    fn from(saved: Saved) -> Self {
        let Saved {
            env,
            runner,
            replay,
            rows,
            learner,
        } = saved;
        let c = replay.config;
        Self {
            lane: Lane::capture(env, runner),
            sampling: replay.sampling,
            config: [c.capacity, c.warmup, c.every, c.updates, c.batch_size],
            seen: replay.seen,
            completed: replay.completed,
            pending: replay.pending,
            remaining: replay.remaining,
            rows: rows.into_iter().map(Experience::from).collect(),
            learner: learner.to_vec(),
        }
    }
}

impl Snapshot {
    fn decode(self) -> Result<Saved> {
        let [capacity, warmup, every, updates, batch_size] = self.config;
        let (env, runner) = self.lane.decode();
        Ok(Saved {
            env,
            runner,
            replay: ReplayState {
                config: ReplayConfig {
                    capacity,
                    warmup,
                    every,
                    updates,
                    batch_size,
                },
                sampling: self.sampling,
                seen: self.seen,
                completed: self.completed,
                pending: self.pending,
                remaining: self.remaining,
            },
            rows: self
                .rows
                .into_iter()
                .map(Experience::row)
                .collect::<Result<_>>()?,
            learner: Bytes::from_bytes_vec(self.learner),
        })
    }
}

// Only the writer sees the original process's Burn objects. Store the six
// snapshots in a single test file, in rule order and then collection order.
const WRITER: &str = "ARBOLEARN_CART_WRITER";
const RULES: [Rule; 2] = [Rule::Dqn, Rule::Double];

#[test]
fn restart_from_disk() -> Result<()> {
    if let Some(path) = env::var_os(WRITER) {
        let mut snapshots = Vec::new();
        for rule in RULES {
            for (_, _, saved) in reference(rule)?.cuts {
                snapshots.push(Snapshot::from(saved));
            }
        }
        let mut file = BufWriter::new(fs::File::create_new(path)?);
        serde_json::to_writer(&mut file, &snapshots)?;
        file.flush()?;
        return Ok(());
    }
    let dir = env::temp_dir().join(format!("arbolearn-cart-{}", std::process::id()));
    let path = dir.join("snapshots.json");
    let mut writer = Command::new(env::current_exe()?);
    writer
        .args(["--exact", "process::restart_from_disk", "--test-threads=1"])
        .env(WRITER, &path);
    fs::create_dir(&dir)?;
    let output = writer.output();
    let data = fs::read(&path);
    fs::remove_dir_all(dir)?;
    let output = output?;
    if !output.status.success() {
        return Err(format!("writer failed: {output:?}").into());
    }
    let data = data?;
    let snapshots: Vec<Snapshot> = serde_json::from_slice(&data)?;
    assert_eq!(snapshots.len(), 6);
    // A partially written envelope must not silently drop a snapshot.
    assert!(serde_json::from_slice::<Vec<Snapshot>>(&data[..data.len() / 2]).is_err());
    let mut records = snapshots.into_iter();
    for rule in RULES {
        let Reference { events, cuts, .. } = reference(rule)?;
        for (end, step, expected) in cuts {
            let saved = records.next().ok_or("missing snapshot")?.decode()?;
            assert_eq!(saved.env, expected.env);
            assert_eq!(saved.runner, expected.runner);
            assert_eq!(saved.replay, expected.replay);
            assert_eq!(saved.rows, expected.rows);
            let mut resumed = Run::resume(rule, saved)?;
            for event in events.get(step..).ok_or("missing continuation")? {
                assert_eq!(
                    &resumed.advance()?,
                    event,
                    "{rule:?} after {end:?} at {step}"
                );
            }
        }
    }
    Ok(())
}
