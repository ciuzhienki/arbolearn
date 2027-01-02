//! Run the midgame benchmark with native MCTS and either zero estimates or a uniform playout.
//!
//! `cargo run --release --manifest-path crates/device/Cargo.toml --example othello -- archives/lab/othello/positions --batch 20 --budget 800`

#[allow(dead_code)]
#[path = "../../bench/compare/src/othello/adapter.rs"]
mod board;
#[path = "othello/model.rs"]
mod model;

use ::othello::PASS;
use arbolearn_device::{Config, Recurrent, Root, Transform};
use board::Othello;
use model::{Model, predict};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "othello <dir> [--batch B] [--budget N] [--repeat R] [--rollout] [--compact | --compare-slots] [--two-passes] [--transform standardized|gumbel] [--workers N | --cuda ID] [--memory]";

#[derive(Clone)]
struct Options {
    directory: PathBuf,
    batch: usize,
    config: Config,
    repeat: u32,
    rollout: bool,
    compact: bool,
    compare_slots: bool,
    pgx: bool,
    workers: usize,
    cuda: Option<usize>,
    memory: bool,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = Self {
            directory: args.next().ok_or(USAGE)?.into(),
            batch: 20,
            config: Config {
                budget: 800,
                ..Config::default()
            },
            repeat: 5,
            rollout: false,
            compact: false,
            compare_slots: false,
            pgx: true,
            workers: 1,
            cuda: None,
            memory: false,
        };
        while let Some(flag) = args.next() {
            let mut next = || args.next().ok_or(USAGE);
            match flag.as_str() {
                "--batch" => options.batch = next()?.parse()?,
                "--budget" => options.config.budget = next()?.parse()?,
                "--repeat" => options.repeat = next()?.parse()?,
                "--workers" => options.workers = next()?.parse()?,
                "--cuda" => options.cuda = Some(next()?.parse()?),
                "--rollout" => options.rollout = true,
                "--compact" => options.compact = true,
                "--compare-slots" => options.compare_slots = true,
                "--two-passes" => options.pgx = false,
                "--memory" => options.memory = true,
                "--transform" => {
                    options.config.transform = match next()?.as_str() {
                        "standardized" => Transform::Standardized,
                        "gumbel" => Transform::Gumbel,
                        _ => return Err(USAGE.into()),
                    }
                }
                _ => return Err(USAGE.into()),
            }
        }
        if options.compact && options.compare_slots {
            return Err("choose one of --compact and --compare-slots".into());
        }
        if options.batch == 0
            || options.config.budget == 0
            || options.repeat == 0
            || options.workers == 0
        {
            return Err("batch, budget, repeat and workers must be positive".into());
        }
        if options.batch > u32::MAX as usize / 65 {
            return Err("too many action slots".into());
        }
        if let Some(device) = options.cuda {
            if options.workers != 1 {
                return Err("--workers applies to CPU searches".into());
            }
            #[cfg(feature = "cuda")]
            if device >= arbolearn_device::cuda::device_count() {
                return Err(format!("CUDA device {device} is unavailable").into());
            }
            #[cfg(not(feature = "cuda"))]
            return Err(
                format!("CUDA device {device} requires building with --features cuda").into(),
            );
        }
        Ok(options)
    }
}

#[derive(serde::Deserialize)]
struct Position {
    moves: Vec<u8>,
}

impl Position {
    fn board(&self) -> Result<Othello> {
        let mut board = Othello::new();
        for &mv in &self.moves {
            let mask = board.move_mask();
            let legal = match mv {
                PASS => mask == 0,
                0..64 => mask & (1u64 << mv) != 0,
                _ => false,
            };
            if board.is_over() || !legal {
                return Err(format!("illegal recorded move {mv}").into());
            }
            board.play(mv);
        }
        if board.is_over() || board.move_mask().count_ones() < 2 {
            return Err("expected a root with at least two placements".into());
        }
        Ok(board)
    }
}

fn positions(directory: &Path, batch: usize) -> Result<Vec<Othello>> {
    let data = std::fs::read(directory.join("midgames-40.json"))?;
    let positions: Vec<Position> = serde_json::from_slice(&data)?;
    if positions.is_empty() {
        return Err("empty midgame file".into());
    }
    let boards = positions
        .iter()
        .take(batch)
        .map(Position::board)
        .collect::<Result<Vec<_>>>()?;
    Ok(boards.into_iter().cycle().take(batch).collect())
}

// No descendant can gain empty squares. A forced pass takes just one slot.
fn slots(boards: &[Othello], compact: bool) -> usize {
    if compact {
        boards
            .iter()
            .map(|b| (b.own() | b.opp()).count_zeros() as usize)
            .max()
            .unwrap_or(0)
            .max(1)
    } else {
        65
    }
}

fn model(
    boards: &[Othello],
    seed: u32,
    rollout: bool,
    pgx: bool,
    compact: bool,
) -> Result<Recurrent<Model, f64, u64>> {
    let width = slots(boards, compact);
    let inputs = boards
        .iter()
        .enumerate()
        .map(|(i, &b)| predict(b, i, seed, rollout, pgx, width))
        .collect::<Vec<_>>();
    Ok(Recurrent::typed(
        &inputs,
        vec![u64::from(rollout), u64::from(pgx)],
    )?)
}

fn decode(boards: &[Othello], actions: &mut [i64]) -> Result<()> {
    for (board, action) in boards.iter().zip(actions) {
        if *action == -1 {
            continue;
        }
        let mask = board.move_mask();
        let rank = u64::try_from(*action)?;
        if rank >= u64::from(mask.count_ones().max(1)) {
            return Err("invalid compact action".into());
        }
        *action = i64::from(model::square(mask, rank).trailing_zeros());
    }
    Ok(())
}

fn check(boards: &[Othello], actions: &[i64]) -> Result<()> {
    if actions.len() != boards.len() {
        return Err("incorrect number of actions".into());
    }
    for (row, (&board, &action)) in boards.iter().zip(actions).enumerate() {
        if !(0..64).contains(&action) || board.move_mask() & (1 << action) == 0 {
            return Err(format!("illegal action {action} at root {row}").into());
        }
    }
    Ok(())
}

struct Trial {
    actions: Vec<i64>,
    search: f64,
    total: f64,
}

// Time a prepared search and a full call separately. Initial playouts and CUDA uploads contribute to the latter. Each trial changes the rollout streams.
fn trial(opts: &Options, boards: &[Othello], roots: &[Root], seed: u32) -> Result<Trial> {
    let start = Instant::now();
    let model = model(boards, seed, opts.rollout, opts.pgx, opts.compact)?;
    let cfg = Config {
        rollout_seed: seed,
        ..opts.config
    };
    let (mut actions, inner, bytes) = if opts.cuda.is_some() {
        #[cfg(feature = "cuda")]
        {
            let device = model.cuda(opts.cuda.ok_or(USAGE)?);
            let mut batch = device.prepare(roots, cfg)?;
            let inner = Instant::now();
            let actions = batch.run_actions()?;
            (actions, inner, Some(batch.tree_bytes()))
        }
        #[cfg(not(feature = "cuda"))]
        return Err("build with --features cuda".into());
    } else {
        let inner = Instant::now();
        let actions = model.search_actions(roots, cfg, opts.workers)?;
        (actions, inner, None::<usize>)
    };
    if opts.compact {
        decode(boards, &mut actions)?;
    }
    let end = Instant::now();
    check(boards, &actions)?;
    if seed == 0 {
        // Check against the full report outside both timed intervals.
        let reference = if opts.compact {
            crate::model(boards, seed, opts.rollout, opts.pgx, false)?
        } else {
            model
        };
        let report = reference.search_columns(roots, cfg, opts.workers)?;
        if report.action != actions {
            return Err("warm-up actions differ from the CPU report".into());
        }
        if report
            .visits
            .as_chunks::<65>()
            .0
            .iter()
            .any(|v| v.iter().sum::<u32>() != cfg.budget)
        {
            return Err("incomplete visit budget".into());
        }
        if opts.memory {
            if let Some(bytes) = bytes {
                println!("CUDA tree and cached states {bytes} bytes");
            } else {
                let model = crate::model(boards, seed, opts.rollout, opts.pgx, opts.compact)?;
                let forest = model.search_forest(roots, cfg, opts.workers)?;
                println!("CPU retained trees {} bytes", forest.tree_bytes());
            }
        }
    }
    Ok(Trial {
        actions,
        search: (end - inner).as_secs_f64(),
        total: (end - start).as_secs_f64(),
    })
}

// Nearest rank for P95, midpoint for the median. Both clocks see the same samples.
fn latency(times: &mut [f64]) -> (f64, f64) {
    times.sort_unstable_by(f64::total_cmp);
    let (lo, hi) = times.split_at(times.len() / 2);
    let median = match (lo.last(), hi.first()) {
        (Some(left), Some(right)) if lo.len() == hi.len() => (left + right) / 2.,
        (_, Some(right)) => *right,
        _ => 0.,
    };
    let p95 = times
        .iter()
        .rev()
        .nth(times.len() / 20)
        .copied()
        .unwrap_or_default();
    (median, p95)
}

#[derive(Default)]
struct Timings {
    search: Vec<f64>,
    total: Vec<f64>,
}

impl Timings {
    fn record(&mut self, t: &Trial) {
        self.search.push(t.search);
        self.total.push(t.total);
    }

    fn print(self, options: &Options, boards: &[Othello]) {
        let processor = match options.cuda {
            Some(index) => format!("CUDA {index}"),
            None => format!("CPU ({} workers)", options.workers),
        };
        let evaluator = if options.rollout {
            "rollout"
        } else {
            "constant"
        };
        let ending = if options.pgx { "Pgx" } else { "two passes" };
        let visits = options.batch as f64 * f64::from(options.config.budget);
        println!(
            "{} × {}, {processor}, {evaluator}, {ending}, {:?}, {} slots",
            options.batch,
            options.config.budget,
            options.config.transform,
            slots(boards, options.compact)
        );
        for (label, mut times) in [("search", self.search), ("with setup", self.total)] {
            let (elapsed, p95) = latency(&mut times);
            println!(
                "arbolearn_device {label} {:.0} visits/s, {:.3} ms per batch",
                visits / elapsed,
                1000. * elapsed
            );
            println!(
                "arbolearn_device {label} P95 {:.3} ms per batch",
                1000. * p95
            );
        }
    }
}

fn measure(options: &Options, boards: &[Othello]) -> Result<()> {
    let roots = (0..boards.len()).map(Root::new).collect::<Vec<_>>();
    let compact = Options {
        compact: true,
        ..options.clone()
    };
    let mut main = Timings::default();
    let mut other = Timings::default();
    let mut wins = 0;
    for seed in 0..=options.repeat {
        let run = |opt: &Options| trial(opt, boards, &roots, seed);
        if options.compare_slots {
            // Keep the seed paired even when running the compact model first.
            let (a, b) = if seed % 2 == 0 {
                (run(options)?, run(&compact)?)
            } else {
                let b = run(&compact)?;
                (run(options)?, b)
            };
            if let Some(row) = a.actions.iter().zip(&b.actions).position(|(x, y)| x != y) {
                return Err(format!("slot layouts disagree at seed {seed}, root {row}").into());
            }
            if seed != 0 {
                main.record(&a);
                other.record(&b);
                wins += u32::from(b.total < a.total);
            }
        } else {
            let t = run(options)?;
            if seed != 0 {
                main.record(&t);
            }
        }
    }
    main.print(options, boards);
    if options.compare_slots {
        other.print(&compact, boards);
        println!(
            "All actions matched. Compact was faster with setup in {wins}/{} pairs.",
            options.repeat
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if matches!(args.peek().map(String::as_str), Some("--help" | "-h")) {
        println!("{USAGE}");
        return Ok(());
    }
    let options = Options::parse(args)?;
    let boards = positions(&options.directory, options.batch)?;
    measure(&options, &boards)
}
