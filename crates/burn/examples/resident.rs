//! Compare three ways to turn CUDA search results into training batches on device 0.
//! Every route runs the same search and trains an identical student. The host uses one thread.

use arbolearn::rng::Rng;
use arbolearn_burn::planning::{CudaPositions, Position, PreparedBatch, Target};
use arbolearn_burn::{Device, Mlp, PolicyValue};
use arbolearn_device::cuda::{CudaDecisionBatch, CudaSearch};
use arbolearn_device::{Config, Edge, Root, State, Table};
use std::ops::RangeInclusive;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PLAYERS: usize = 3;
const STATES: usize = 256;
const FEATURES: usize = 32;
const HIDDEN: usize = 64;
const RATE: f64 = 3e-3;
// Each of the three routes goes first once before timing starts.
const WARMUP: usize = 3;
const TOLERANCE: f64 = 1e-5;
const MAX_WORKSPACE: usize = 1 << 30;
const USAGE: &str =
    "Usage: resident [--batch 256] [--actions 16] [--budget 32] [--repeats 21] [--steps 8]
Limits: batch 1-65536, actions 2-1024, budget 1-4096, repeats 1-10000, steps 2-10000";

#[derive(Clone, Copy)]
struct Options {
    batch: usize,
    actions: usize,
    budget: usize,
    repeats: usize,
    steps: usize,
}

impl Options {
    /// Return `None` when the user asks for help.
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut options = Self {
            batch: 256,
            actions: 16,
            budget: 32,
            repeats: 21,
            steps: 8,
        };
        while let Some(flag) = args.next() {
            let (slot, range): (_, RangeInclusive<usize>) = match flag.as_str() {
                "--batch" => (&mut options.batch, 1..=65_536),
                "--actions" => (&mut options.actions, 2..=1024),
                "--budget" => (&mut options.budget, 1..=4096),
                "--repeats" => (&mut options.repeats, 1..=10_000),
                "--steps" => (&mut options.steps, 2..=10_000),
                "--help" | "-h" => return Ok(None),
                _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
            };
            let text = args.next().ok_or(format!("{flag} needs a value"))?;
            *slot = text
                .parse::<usize>()
                .ok()
                .filter(|n| range.contains(n))
                .ok_or_else(|| format!("{flag} must be in {range:?}, got {text}"))?;
        }
        if options
            .workspace_bytes()
            .is_none_or(|bytes| bytes > MAX_WORKSPACE)
        {
            return Err("the search workspace would exceed 1 GiB: \
                reduce --batch, --actions or --budget"
                .into());
        }
        Ok(Some(options))
    }

    /// Upper bound on the tree and root buffers, with a node for every visit.
    fn workspace_bytes(&self) -> Option<usize> {
        let (a, p) = (self.actions, PLAYERS);
        let node = 4 * (6 + a) + 8 * (1 + 3 * p + a);
        let root = 4 * (6 + 2 * a) + 8 * (3 + 2 * a + 2 * p + a * p);
        node.checked_mul(self.budget.checked_add(1)?)?
            .checked_add(root)?
            .checked_mul(self.batch)
    }
}

/// A random cyclic game, with fixed features and legal actions for each state.
struct Game {
    table: Table,
    features: Vec<Vec<f32>>,
    legal: Vec<Vec<usize>>,
}

impl Game {
    fn new(actions: usize) -> Result<Self> {
        let mut rng = Rng::new(17);
        let mut states = Vec::with_capacity(STATES);
        let mut features = Vec::with_capacity(STATES);
        let mut legal = Vec::with_capacity(STATES);
        for s in 0..STATES {
            // Forbid every fourth slot, shifted by state. Two slots always include a legal one.
            let open = |a: &usize| !(s + a).is_multiple_of(4);
            let mut vector = |scale: f64| -> Vec<f64> {
                (0..PLAYERS)
                    .map(|_| scale * (2. * rng.open01() - 1.))
                    .collect()
            };
            let value = vector(0.5);
            let edges = (0..actions)
                .map(|a| {
                    open(&a).then(|| Edge {
                        prior: 1. + (a % 3) as f64,
                        child: (s * 7 + a * 13 + 1) % STATES,
                        reward: vector(0.1),
                        discount: 0.9,
                    })
                })
                .collect();
            states.push(State {
                player: s % PLAYERS,
                chance: false,
                value,
                actions: edges,
            });
            legal.push((0..actions).filter(open).collect());
            features.push(
                (0..FEATURES)
                    .map(|_| (2. * rng.open01() - 1.) as f32)
                    .collect(),
            );
        }
        Ok(Self {
            table: Table::new(&states)?,
            features,
            legal,
        })
    }

    fn positions(&self, batch: usize) -> Vec<Position<'_>> {
        self.features
            .iter()
            .zip(&self.legal)
            .map(|(features, legal)| Position { features, legal })
            .cycle()
            .take(batch)
            .collect()
    }
}

/// Search again, then prepare labels.
#[derive(Clone, Copy)]
enum Route {
    Host,
    Decisions,
    Direct,
}

const ROUTES: [(&str, Route); 3] = [
    ("1. host readback and upload", Route::Host),
    ("2. resident decision batch", Route::Decisions),
    ("3. direct from workspace", Route::Direct),
];

/// Convert the results of a completed search.
#[derive(Clone, Copy)]
enum Fixed {
    Host,
    Decisions,
    Forest,
}

struct Bench<'a> {
    rows: Vec<Position<'a>>,
    positions: CudaPositions,
    workspace: CudaSearch<'a>,
}

impl Bench<'_> {
    fn prepare(&mut self, learner: &PolicyValue<Mlp>, route: Route) -> Result<PreparedBatch> {
        match route {
            Route::Host => host(learner, &self.rows, &self.workspace.run_decisions()?),
            Route::Decisions => {
                let decisions = self.workspace.run_decisions()?;
                Ok(learner.prepare_cuda_decisions(&self.positions, &decisions)?)
            }
            Route::Direct => {
                Ok(learner.prepare_cuda_decisions(&self.positions, &mut self.workspace)?)
            }
        }
    }
}

// Features and legal slots are borrowed. Only the labels are read back before the upload.
fn host(
    learner: &PolicyValue<Mlp>,
    rows: &[Position<'_>],
    decisions: &CudaDecisionBatch,
) -> Result<PreparedBatch> {
    let labels = decisions.read()?;
    let targets: Vec<_> = rows
        .iter()
        .zip(labels.policy.as_slice().chunks_exact(labels.actions))
        .zip(labels.value.as_slice().chunks_exact(labels.players))
        .map(|((&position, policy), value)| Target {
            position,
            policy,
            value,
        })
        .collect();
    Ok(learner.prepare_indexed(&targets.iter().collect::<Vec<_>>(), None)?)
}

fn student(actions: usize, device: &Device) -> Result<PolicyValue<Mlp>> {
    let network = Mlp::new(FEATURES, HIDDEN, actions + PLAYERS, device, 37)?;
    Ok(PolicyValue::indexed(network, PLAYERS, device, RATE)?)
}

fn sync(device: &Device) -> Result<()> {
    device
        .sync()
        .map_err(|_| "CUDA synchronization failed".into())
}

/// Milliseconds until all device work is complete. The caller drops the output after timing.
fn timed<T>(device: &Device, run: impl FnOnce() -> Result<T>) -> Result<(f64, T)> {
    sync(device)?;
    let start = Instant::now();
    let output = run()?;
    sync(device)?;
    Ok((start.elapsed().as_secs_f64() * 1000., output))
}

fn median(mut times: Vec<f64>) -> Result<f64> {
    times.sort_by(f64::total_cmp);
    let high = times.get(times.len() / 2);
    let low = times.get(times.len().saturating_sub(1) / 2);
    let (Some(low), Some(high)) = (low, high) else {
        return Err("no timing samples".into());
    };
    Ok(f64::midpoint(*low, *high))
}

/// Rotate which route goes first in each round. Results keep the order of `routes`.
fn compare<T: Copy, const N: usize>(
    options: Options,
    device: &Device,
    routes: [(&'static str, T); N],
    mut run: impl FnMut(T) -> Result<PreparedBatch>,
) -> Result<Vec<(&'static str, f64)>> {
    let mut samples = routes.map(|(name, route)| (name, route, Vec::new()));
    let rounds = WARMUP + options.repeats;
    for round in 0..rounds {
        for (name, route, times) in &mut samples {
            let (elapsed, batch) = timed(device, || run(*route))?;
            if batch.rows() != options.batch {
                return Err(format!("{name}: incomplete batch").into());
            }
            if round >= WARMUP {
                times.push(elapsed);
            }
        }
        samples.rotate_left(1);
    }
    samples.rotate_right(rounds % N);
    samples
        .into_iter()
        .map(|(name, _, times)| Ok((name, median(times)?)))
        .collect()
}

fn show(title: &str, results: &[(&str, f64)]) {
    println!("\n{title}");
    let baseline = results.first().map_or(f64::NAN, |&(_, ms)| ms);
    for (name, ms) in results {
        println!("  {name:<30} {ms:>10.4} ms  {:>7.2}x", baseline / ms);
    }
}

fn check_same(expected: &CudaDecisionBatch, actual: &CudaDecisionBatch) -> Result<()> {
    let (x, y) = (expected.read()?, actual.read()?);
    if x.policy.as_slice() != y.policy.as_slice() || x.value.as_slice() != y.value.as_slice() {
        return Err("repeated searches gave different labels".into());
    }
    Ok(())
}

struct Trained {
    initial: Vec<f64>,
    weights: Vec<f64>,
    losses: Vec<f64>,
}

/// Start from the same weights and prepare a fresh batch before every optimizer step.
fn train(
    options: Options,
    device: &Device,
    bench: &mut Bench<'_>,
    route: Route,
) -> Result<Trained> {
    let mut learner = student(options.actions, device)?;
    let initial = learner.model().export()?.data;
    let mut losses = Vec::with_capacity(options.steps);
    for _ in 0..options.steps {
        let batch = bench.prepare(&learner, route)?;
        losses.push(f64::from(learner.update_prepared(&batch)?));
    }
    Ok(Trained {
        initial,
        weights: learner.model().export()?.data,
        losses,
    })
}

fn difference(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err("training results have different lengths".into());
    }
    Ok(x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max))
}

fn check_training(options: Options, device: &Device, bench: &mut Bench<'_>) -> Result<()> {
    // Finish kernel selection before comparing floating-point results.
    train(options, device, bench, Route::Host)?;
    println!("\nTraining from identical weights, {} steps", options.steps);
    let mut reference: Option<Trained> = None;
    for (name, route) in ROUTES {
        let result = train(options, device, bench, route)?;
        let (Some(first), Some(last)) = (result.losses.first(), result.losses.last()) else {
            return Err("no training losses".into());
        };
        if last >= first || result.weights == result.initial {
            return Err(format!("{name}: no learning, loss {first} -> {last}").into());
        }
        let expected = reference.as_ref().unwrap_or(&result);
        if expected.initial != result.initial {
            return Err(format!("{name}: different initial weights").into());
        }
        let loss = difference(&expected.losses, &result.losses)?;
        let weight = difference(&expected.weights, &result.weights)?;
        println!(
            "  {name:<30} loss {first:.6} -> {last:.6}, max difference: loss {loss:.1e}, weight {weight:.1e}"
        );
        if loss > TOLERANCE || weight > TOLERANCE {
            return Err(format!("{name}: training differs from the host route").into());
        }
        reference.get_or_insert(result);
    }
    println!("  All routes agree within {TOLERANCE:.0e}.");
    Ok(())
}

fn main() -> Result<()> {
    let Some(options) = Options::parse(std::env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    let device = Device::cuda(0);
    let game = Game::new(options.actions)?;
    let table = game.table.cuda(0);
    let roots: Vec<_> = (0..options.batch).map(|i| Root::new(i % STATES)).collect();
    let config = Config {
        budget: u32::try_from(options.budget)?,
        search_single_action: true,
        ..Default::default()
    };
    let learner = student(options.actions, &device)?;
    let rows = game.positions(options.batch);
    let mut bench = Bench {
        positions: learner.prepare_cuda_positions(&rows)?,
        rows,
        workspace: table.prepare(&roots, config)?,
    };
    println!(
        "CUDA device 0: batch {}, actions {}, players {PLAYERS}, budget {}, {} timed rounds",
        options.batch, options.actions, options.budget, options.repeats
    );
    println!("Times are medians. Ratios above 1 are faster than the host route.");

    let decisions = bench.workspace.run_decisions()?;
    let forest = table.search_forest(&roots, config)?;
    check_same(&decisions, &forest.improved_decisions()?)?;

    let mut uploads = Vec::new();
    for round in 0..WARMUP + options.repeats {
        let (elapsed, _positions) =
            timed(&device, || Ok(learner.prepare_cuda_positions(&bench.rows)?))?;
        if round >= WARMUP {
            uploads.push(elapsed);
        }
    }
    println!(
        "\nOne-time feature and mask upload for resident routes: {:.4} ms (excluded below)",
        median(uploads)?
    );

    let fixed = [
        ("host readback and upload", Fixed::Host),
        ("resident decision batch", Fixed::Decisions),
        ("saved search (forest)", Fixed::Forest),
    ];
    let results = compare(options, &device, fixed, |source| match source {
        Fixed::Host => host(&learner, &bench.rows, &decisions),
        Fixed::Decisions => Ok(learner.prepare_cuda_decisions(&bench.positions, &decisions)?),
        Fixed::Forest => Ok(learner.prepare_cuda_decisions(&bench.positions, &forest)?),
    })?;
    show(
        "Preparation only, converting the same labels each time",
        &results,
    );

    let results = compare(options, &device, ROUTES, |route| {
        bench.prepare(&learner, route)
    })?;
    show("Search and preparation", &results);
    check_same(&decisions, &bench.workspace.run_decisions()?)?;

    check_training(options, &device, &mut bench)
}
