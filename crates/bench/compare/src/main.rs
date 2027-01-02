//! Compare Rust libraries on Othello. `scripts/bench/compare` runs the benchmark on a committed snapshot.
//!
//! - `panel <count> <empties> <seed> <threads>` reports every solved position and the moves chosen by all Rust adapters.
//! - `selfplay <library> <workers> <games> <budget> [--reuse] [--trial <seed>]` times complete games with one search per decision.
//! - `positions <dir> [<endgames> [<seed>]]` writes the positions.
//! - `value-roots <count> <seed>` prints solved roots before the outcome filter.
//! - `timing <library> <dir> <commit> <date> <machine>` prints the records of speed and memory of one library as lines of JSON; run it alone on one core.
//! - `strength <library> <dir> <commit> <date> <machine> <threads>` prints the records of endgame accuracy, searched on `threads` threads.
//! - `memory <library> <dir> <index> <budget>` prints the memory per visit of one search, for `run`.
//! - `collect` reads the JSON lines of one run from standard input and writes its archive to standard output.

mod adapters;
mod collect;
mod measure;
mod othello;
mod positions;
#[cfg(test)]
mod probe;
mod selfplay;

use adapters::{Eval, Library};
use measure::{Context, Record};
use positions::Position;
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode};

const ENDGAME_FILE: &str = "endgames-14.json";
const MIDGAME_FILE: &str = "midgames-40.json";
const SEED: u64 = 2026;
const MEMORY_SAMPLES: usize = 5;
const MEMORY_BUDGET: u32 = 10_000;

fn usage() -> ExitCode {
    eprintln!(
        "usage: arbolearn-compare selfplay <library> <workers> <games> <budget> [--reuse] [--trial <seed>]\n       arbolearn-compare panel <count> <empties> <seed> <threads>\n       arbolearn-compare positions <dir> [<endgames> [<seed>]]\n       arbolearn-compare value-roots <count> <seed>\n       arbolearn-compare timing <library> <dir> <commit> <date> <machine>\n       arbolearn-compare strength <library> <dir> <commit> <date> <machine> <threads>\n       arbolearn-compare memory <library> <dir> <index> <budget>\n       arbolearn-compare collect"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match words.as_slice() {
        ["panel", count, empties, seed, threads] => {
            match (
                count.parse(),
                empties.parse(),
                seed.parse(),
                threads.parse(),
            ) {
                (Ok(n), Ok(k), Ok(s), Ok(t)) => measure::panel(n, k, s, t),
                _ => return usage(),
            }
        }
        ["selfplay", library, workers, games, budget, flags @ ..] => {
            let (reuse, rest) = match flags {
                ["--reuse", rest @ ..] => (true, rest),
                rest => (false, rest),
            };
            let trial = match rest {
                [] => None,
                ["--trial", seed] => match seed.parse() {
                    Ok(seed) => Some(seed),
                    Err(_) => return usage(),
                },
                _ => return usage(),
            };
            match (
                Library::from_id(library),
                workers.parse(),
                games.parse(),
                budget.parse(),
            ) {
                (Some(library), Ok(workers), Ok(games), Ok(budget)) => {
                    selfplay::run(library, workers, games, budget, reuse, trial)
                }
                _ => return usage(),
            }
        }
        ["value-roots", count, seed] => match (count.parse(), seed.parse()) {
            (Ok(n), Ok(s)) if n > 0 => {
                serde_json::to_writer(std::io::stdout().lock(), &positions::value_roots(n, 14, s))
                    .map_err(Into::into)
            }
            _ => return usage(),
        },
        ["positions", dir] => write_positions(Path::new(dir), 1000, SEED),
        ["positions", dir, count] => match count.parse() {
            Ok(n) => write_positions(Path::new(dir), n, SEED),
            Err(_) => return usage(),
        },
        ["positions", dir, count, seed] => match (count.parse(), seed.parse()) {
            (Ok(n), Ok(seed)) => write_positions(Path::new(dir), n, seed),
            _ => return usage(),
        },
        [
            part @ ("timing" | "strength"),
            library,
            dir,
            commit,
            date,
            machine,
            rest @ ..,
        ] => {
            let threads = match (part, rest) {
                (&"timing", []) => 1,
                (&"strength", [threads]) => match threads.parse() {
                    Ok(n) => n,
                    Err(_) => return usage(),
                },
                _ => return usage(),
            };
            let Some(library) = Library::from_id(library) else {
                return usage();
            };
            let context = Context {
                commit: (*commit).to_owned(),
                date: (*date).to_owned(),
                machine: (*machine).to_owned(),
            };
            if *part == "timing" {
                timing(library, Path::new(dir), &context)
            } else {
                strength(library, Path::new(dir), &context, threads)
            }
        }
        ["memory", library, dir, index, budget] => {
            match (Library::from_id(library), index.parse(), budget.parse()) {
                (Some(library), Ok(index), Ok(budget)) => {
                    memory(library, Path::new(dir), index, budget)
                }
                _ => return usage(),
            }
        }
        ["collect"] => collect::write(std::io::stdin().lock(), std::io::stdout().lock()),
        _ => return usage(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("arbolearn-compare: {e}");
            ExitCode::FAILURE
        }
    }
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn write_positions(dir: &Path, endgames: usize, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join(MIDGAME_FILE),
        serde_json::to_string(&positions::midgames(20, 40, seed))?,
    )?;
    std::fs::write(
        dir.join(ENDGAME_FILE),
        serde_json::to_string(&positions::endgames(endgames, 14, seed))?,
    )?;
    Ok(())
}

fn read(dir: &Path, file: &str) -> Result<Vec<Position>> {
    let positions: Vec<Position> = serde_json::from_str(&std::fs::read_to_string(dir.join(file))?)?;
    if positions.is_empty() {
        return Err(format!("{file} holds no position").into());
    }
    Ok(positions)
}

/// Prints `record` as a line of JSON, and its value to standard error.
fn emit(record: &Record) -> Result<()> {
    eprintln!(
        "{} {} {} x{}: {:.1}",
        record.library, record.metric, record.budget, record.batch, record.value
    );
    writeln!(
        std::io::stdout().lock(),
        "{}",
        serde_json::to_string(record)?
    )?;
    Ok(())
}

/// Prints the records of speed and memory of `library`.
fn timing(library: Library, dir: &Path, context: &Context) -> Result<()> {
    let midgames = read(dir, MIDGAME_FILE)?;
    for budget in [800, 10_000] {
        let v = measure::speed(library, &midgames, budget, Eval::Rollout);
        emit(&context.record(library, "visits_per_second", budget, 1, v, None))?;
    }
    let v = measure::speed(library, &midgames, 10_000, Eval::Constant);
    emit(&context.record(library, "visits_per_second_constant", 10_000, 1, v, None))?;
    if let Some(v) = measure::batch_speed(library, &midgames, 800, 256) {
        emit(&context.record(library, "visits_per_second", 800, 256, v, None))?;
    }
    // Each sample in a fresh process, whose peak memory only that search raises.
    let exe = std::env::current_exe()?;
    let samples = MEMORY_SAMPLES.min(midgames.len());
    let mut total = 0.0;
    for index in 0..samples {
        let output = Command::new(&exe)
            .args(["memory", library.id()])
            .arg(dir)
            .args([index.to_string(), MEMORY_BUDGET.to_string()])
            .output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
        }
        total += String::from_utf8(output.stdout)?.trim().parse::<f64>()?;
    }
    emit(&context.record(
        library,
        "bytes_per_visit",
        MEMORY_BUDGET,
        1,
        total / samples as f64,
        None,
    ))
}

/// Prints the records of endgame accuracy of `library`, searched on `threads` threads.
fn strength(library: Library, dir: &Path, context: &Context, threads: usize) -> Result<()> {
    let endgames = read(dir, ENDGAME_FILE)?;
    for budget in [64, 256, 1024] {
        let hits = measure::endgame_hits(library, &endgames, budget, threads);
        emit(&context.strength(library, budget, hits, endgames.len()))?;
    }
    Ok(())
}

/// Prints the growth of the peak memory per visit of one search from midgame `index`.
fn memory(library: Library, dir: &Path, index: usize, budget: u32) -> Result<()> {
    let midgames = read(dir, MIDGAME_FILE)?;
    let root = midgames.get(index).ok_or("no such midgame")?.state();
    let before = measure::peak_memory().ok_or("no peak memory in /proc/self/status")?;
    library.best_move(&root, budget, index as u64, Eval::Rollout);
    let after = measure::peak_memory().ok_or("no peak memory in /proc/self/status")?;
    println!(
        "{}",
        after.saturating_sub(before) as f64 / f64::from(budget)
    );
    Ok(())
}
