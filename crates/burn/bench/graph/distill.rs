//! Separate diagnostic overlay. Only public Learner::update enters each fit.
use super::super::{CategoricalPpo, Error, PpoConfig, Rng, Update};
use crate::{
    _capture::Snapshot as Model, Device, Mlp, ResidualConfig, ResidualNet, ppo::CudaDistiller,
};
use arbolearn::{
    rl::{Discrete, Step, Transition, training::Learner},
    root::TrainingTargets,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

type Row = Transition<Discrete<Vec<f32>, usize>, usize, f64, TrainingTargets<usize>>;

#[derive(Clone, Copy, Serialize)]
struct Shape {
    network: &'static str,
    inputs: usize,
    width: usize,
    actions: usize,
    batch: usize,
    rows: usize,
}

impl Shape {
    fn read() -> Result<Self, Error> {
        let value = match std::env::var("ARBOLEARN_TEACHER_SHAPE") {
            Ok(v) => v,
            Err(std::env::VarError::NotPresent) => "mlp,2,31,3,17,69".to_owned(),
            Err(_) => return Err(Error::Dimensions),
        };
        let parts = value.split(',').collect::<Vec<_>>();
        let [model, n, h, k, b, r] = parts.as_slice() else {
            return Err(Error::Dimensions);
        };
        let size = |s: &str| {
            s.parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or(Error::Dimensions)
        };
        let network = match *model {
            "mlp" => "mlp",
            "residual" => "residual",
            _ => return Err(Error::Dimensions),
        };
        let shape = Self {
            network,
            inputs: size(n)?,
            width: size(h)?,
            actions: size(k)?,
            batch: size(b)?,
            rows: size(r)?,
        };
        if shape.actions < 2 || shape.rows < shape.batch {
            return Err(Error::Dimensions);
        }
        Ok(shape)
    }

    fn teacher(self, rng: &mut Rng) -> Vec<Row> {
        (0..self.rows)
            .map(|i| {
                let state = (0..self.inputs)
                    .map(|_| rng.open01() as f32 - 0.5)
                    .collect::<Vec<_>>();
                let x = state.first().copied().unwrap_or_default();
                let y = state.get(1).copied().unwrap_or_default();
                let k = i % (self.actions - 1);
                let slot = if k == 0 { 0 } else { k + 1 };
                Transition {
                    observation: Discrete::new(state, [slot, 1]),
                    action: slot,
                    next: Step::terminal(Discrete::new(vec![0.; self.inputs], []), 0.),
                    info: TrainingTargets {
                        policy: vec![(slot, 0.75), (1, 0.25)],
                        value: Some(f64::from(x - y)),
                    },
                }
            })
            .collect()
    }
}

fn sync(d: &Device) -> Result<(), Error> {
    d.sync()
        .map_err(|_| Error::Cuda("waiting for teacher diagnostic"))
}

fn unix_ns() -> Result<u128, Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .map_err(|_| Error::Output)
}

const CALLS: usize = 64;
const WARM: usize = 2;
const PAIRS: usize = WARM + 8;

#[derive(Serialize)]
struct Task {
    tid: u32,
    name: String,
    started: Option<u64>,
    processor: Option<u32>,
    cpu_ns: u64,
    wait_ns: u64,
    slices: u64,
}

fn task(dir: &Path) -> Option<Task> {
    let tid = dir.file_name()?.to_str()?.parse().ok()?;
    let sched = fs::read_to_string(dir.join("schedstat")).ok()?;
    let mut counts = sched.split_whitespace();
    let name = fs::read_to_string(dir.join("comm"))
        .unwrap_or_default()
        .trim()
        .to_owned();
    // The task name inside stat may itself contain spaces and parentheses.
    let stat = fs::read_to_string(dir.join("stat")).unwrap_or_default();
    let tail = stat.rsplit_once(')').map_or("", |(_, rest)| rest);
    Some(Task {
        tid,
        name,
        started: tail
            .split_whitespace()
            .nth(22 - 3)
            .and_then(|v| v.parse().ok()),
        processor: tail
            .split_whitespace()
            .nth(39 - 3)
            .and_then(|v| v.parse().ok()),
        cpu_ns: counts.next()?.parse().ok()?,
        wait_ns: counts.next()?.parse().ok()?,
        slices: counts.next()?.parse().ok()?,
    })
}

#[derive(Serialize)]
struct Snapshot {
    begin_ns: u128,
    end_ns: u128,
    threads: Option<Vec<Task>>,
    cgroup: Option<BTreeMap<String, u64>>,
}

fn sample() -> Result<Snapshot, Error> {
    let begin_ns = unix_ns()?;
    let threads = fs::read_dir("/proc/self/task").ok().map(|entries| {
        entries
            .filter_map(|entry| task(&entry.ok()?.path()))
            .collect()
    });
    let cgroup = fs::read_to_string("/sys/fs/cgroup/cpu.stat")
        .ok()
        .map(|raw| {
            raw.lines()
                .filter_map(|line| {
                    let (key, value) = line.split_once(' ')?;
                    Some((key.to_owned(), value.trim().parse().ok()?))
                })
                .collect()
        });
    Ok(Snapshot {
        begin_ns,
        end_ns: unix_ns()?,
        threads,
        cgroup,
    })
}

#[derive(Serialize)]
struct Fit {
    start_ns: u128,
    stop_ns: u128,
    ns: u128,
    loss: f64,
}

#[derive(Serialize)]
struct Block {
    pair: usize,
    warm: bool,
    graph: bool,
    before: Snapshot,
    fits: Vec<Fit>,
    after: Snapshot,
}

fn block(
    device: &Device,
    data: &[Vec<&Row>],
    shape: Shape,
    pair: usize,
    graph: bool,
    teacher: &mut impl Learner<Row, Report = Update, Error = Error>,
) -> Result<Block, Error> {
    let mut fits = Vec::with_capacity(CALLS);
    sync(device)?;
    let before = sample()?;
    for rows in data {
        sync(device)?;
        let start_ns = unix_ns()?;
        let start = Instant::now();
        let result = teacher.update(rows)?;
        sync(device)?;
        let ns = start.elapsed().as_nanos();
        let stop_ns = unix_ns()?;
        assert_eq!(
            (result.samples, result.steps),
            (shape.rows, shape.rows.div_ceil(shape.batch) * 2)
        );
        fits.push(Fit {
            start_ns,
            stop_ns,
            ns,
            loss: result.mean_loss,
        });
    }
    let after = sample()?;
    Ok(Block {
        pair,
        warm: pair < WARM,
        graph,
        before,
        fits,
        after,
    })
}

fn close(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= 2e-5 * (1. + y.abs())
}

fn interleaved(graph_first: bool) -> Result<(), Error> {
    let device = Device::cuda(0);
    let shape = Shape::read()?;
    let heads = shape.actions.checked_add(1).ok_or(Error::Dimensions)?;
    if shape.network == "mlp" {
        measure(
            &device,
            shape,
            graph_first,
            || Mlp::new(shape.inputs, shape.width, heads, &device, 109),
            |model| Ok(model.export()?.data),
        )
    } else {
        let layout = ResidualConfig {
            image: [1, shape.inputs, 1],
            width: shape.width,
            blocks: 1,
            actions: shape.actions,
            values: 1,
        };
        measure(
            &device,
            shape,
            graph_first,
            || ResidualNet::new(layout, &device, 109),
            |model| Ok(model.export()?.into_iter().map(f64::from).collect()),
        )
    }
}

fn measure<M: Model>(
    device: &Device,
    shape: Shape,
    graph_first: bool,
    make: impl Fn() -> Result<M, Error>,
    export: impl Fn(&M) -> Result<Vec<f64>, Error>,
) -> Result<(), Error> {
    let config = PpoConfig {
        epochs: 2,
        batch_size: shape.batch,
        ..PpoConfig::default()
    };
    let mut a = CategoricalPpo::new(make()?, device, config)?;
    let mut b = CategoricalPpo::new(make()?, device, config)?;
    assert_eq!(export(a.model())?, export(b.model())?);
    let (mut rng, mut peer, mut source) = (Rng::new(127), Rng::new(127), Rng::new(107));
    let caller = fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|dir| dir.file_name()?.to_str()?.parse::<u32>().ok());
    let mut traces = Vec::with_capacity(PAIRS * 2);
    let mut control = b.distiller(&mut peer);
    sync(device)?;
    let start = Instant::now();
    let mut session = CudaDistiller::try_from(a.distiller(&mut rng))?;
    sync(device)?;
    let record_ns = start.elapsed().as_nanos();
    for pair in 0..PAIRS {
        let owned = (0..CALLS)
            .map(|_| shape.teacher(&mut source))
            .collect::<Vec<_>>();
        let data = owned
            .iter()
            .map(|rows| rows.iter().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let first = graph_first == pair.is_multiple_of(2);
        for graph in [first, !first] {
            let trace = if graph {
                block(device, &data, shape, pair, true, &mut session)?
            } else {
                block(device, &data, shape, pair, false, &mut control)?
            };
            traces.push(trace);
        }
        assert_eq!(*session.owner.rng, *control.rng);
    }
    assert_eq!(
        session.submitted,
        PAIRS * CALLS * 2 * (shape.rows / shape.batch)
    );
    drop(session);
    let graph = export(a.model())?;
    let eager = export(b.model())?;
    // Defer serialization, printing and the final export until both trajectories finish.
    println!();
    for trace in &traces {
        println!(
            "ppo_block {}",
            serde_json::to_string(trace).map_err(|_| Error::Output)?
        );
    }
    let check = serde_json::json!({
        "pid":std::process::id(), "caller":caller, "graph_first":graph_first,
        "record_ns":record_ns, "graph":graph, "eager":eager, "shape":shape
    });
    println!("ppo_check {check}");
    assert!(!graph.is_empty());
    assert_eq!(graph.len(), eager.len());
    assert!(graph.iter().zip(&eager).all(|(&x, &y)| close(x, y)));
    for [left, right] in traces.as_chunks::<2>().0 {
        let (g, e) = if left.graph {
            (left, right)
        } else {
            (right, left)
        };
        assert!(
            g.fits
                .iter()
                .zip(&e.fits)
                .all(|(x, y)| close(x.loss, y.loss))
        );
    }
    Ok(())
}

#[test]
#[ignore = "paired CUDA timing with graph first in even pairs"]
fn search_interleaved_ge() -> Result<(), Error> {
    interleaved(true)
}

#[test]
#[ignore = "paired CUDA timing with eager first in even pairs"]
fn search_interleaved_eg() -> Result<(), Error> {
    interleaved(false)
}
