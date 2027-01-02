//! Speed, endgame accuracy and memory records for individual comparison runs.

use crate::adapters::{Eval, Library};
use crate::positions::Position;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// One benchmark observation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub library: String,
    pub metric: String,
    pub budget: u32,
    pub batch: u32,
    pub value: f64,
    pub interval: Option<(f64, f64)>,
    /// Number of solved positions behind this rate. Earlier runs used 1000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endgames: Option<usize>,
    pub version: String,
    pub commit: String,
    pub dirty: bool,
    /// Revision of the local harness, distinct from the library under test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<String>,
    pub date: String,
    pub machine: String,
    /// Deviations from the standard measurement procedure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Preserve the paired observations. The schedule only decides which thread handles a position. Seeds and output order depend on its index alone.
pub fn panel(count: usize, empties: u32, seed: u64, threads: usize) -> crate::Result<()> {
    if count == 0 || !(2..=14).contains(&empties) || threads == 0 {
        return Err("need positive count and threads, and 2 to 14 empty squares".into());
    }
    let positions = crate::positions::endgames_with_threads(count, empties, seed, threads);
    let threads = threads.min(count);
    let rows = std::thread::scope(|scope| {
        let tasks: Vec<_> = positions
            .chunks(count.div_ceil(threads))
            .enumerate()
            .map(|(chunk, group)| {
                scope.spawn(move || {
                    group
                        .iter()
                        .enumerate()
                        .map(|(offset, p)| {
                            let i = chunk * count.div_ceil(threads) + offset;
                            let search_seed = seed.wrapping_add(i as u64);
                            let state = p.state();
                            let mut choices = std::collections::BTreeMap::new();
                            for &library in Library::ALL {
                                let moves = [64, 256, 1024].map(|budget| {
                                    let action = library.best_move(
                                        &state,
                                        budget,
                                        search_seed,
                                        Eval::Rollout,
                                    );
                                    assert!(p.values.iter().any(|&(m, _)| m == action));
                                    action
                                });
                                choices.insert(library.id(), moves);
                            }
                            serde_json::json!({"position":p, "seed":search_seed, "choices":choices})
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        tasks
            .into_iter()
            .flat_map(|h| h.join().expect("search thread failed"))
            .collect::<Vec<_>>()
    });
    println!(
        "{}",
        serde_json::json!({
            "seed":seed, "empties":empties,"budgets":[64,256,1024],"rows":rows
        })
    );
    Ok(())
}

/// Where and when a run happened. Scratch runs can append `+dirty` to their base commit.
pub struct Context {
    pub commit: String,
    pub date: String,
    pub machine: String,
}

impl Context {
    pub fn record(
        &self,
        library: Library,
        metric: &str,
        budget: u32,
        batch: u32,
        value: f64,
        interval: Option<(f64, f64)>,
    ) -> Record {
        let (commit, dirty) = match library {
            Library::Zxqfl | Library::Mctrust => ("crates.io", false),
            Library::Ours { .. } => match self.commit.strip_suffix("+dirty") {
                Some(base) => (base, true),
                None => (self.commit.as_str(), false),
            },
        };
        Record {
            library: library.id().to_owned(),
            metric: metric.to_owned(),
            budget,
            batch,
            value,
            interval,
            endgames: None,
            version: library.version().to_owned(),
            commit: commit.to_owned(),
            dirty,
            harness: std::env::var("ARBOLEARN_BENCH_HARNESS").ok(),
            date: self.date.clone(),
            machine: self.machine.clone(),
            note: (library == Library::Mctrust && metric != "visits_per_second_constant")
                .then(|| "Native random rollout builds a legal action vector at each step.".into()),
        }
    }

    /// Record the rate, its Wilson interval, and the sample size together.
    pub fn strength(&self, library: Library, budget: u32, hits: usize, endgames: usize) -> Record {
        let (p, (low, high)) = wilson(hits, endgames);
        Record {
            endgames: Some(endgames),
            ..self.record(
                library,
                "endgame_optimal_rate",
                budget,
                1,
                100.0 * p,
                Some((100.0 * low, 100.0 * high)),
            )
        }
    }
}

/// Visits per second of one search at a time over `positions`.
pub fn speed(library: Library, positions: &[Position], budget: u32, eval: Eval) -> f64 {
    let roots: Vec<_> = positions.iter().map(Position::state).collect();
    // One search outside the timing, so that the first allocations count for no library.
    library.best_move(&roots[0], budget.min(100), 1, eval);
    let start = Instant::now();
    for (i, root) in roots.iter().enumerate() {
        library.best_move(root, budget, i as u64, eval);
    }
    f64::from(budget) * roots.len() as f64 / start.elapsed().as_secs_f64()
}

/// Visits per second of `trees` searches at once, cycling over `positions`, or `None` when the library does not batch across trees.
pub fn batch_speed(
    library: Library,
    positions: &[Position],
    budget: u32,
    trees: usize,
) -> Option<f64> {
    let roots: Vec<_> = positions
        .iter()
        .map(Position::state)
        .cycle()
        .take(trees)
        .collect();
    let start = Instant::now();
    library.batch(&roots, budget, 1, Eval::Rollout)?;
    Some(f64::from(budget) * trees as f64 / start.elapsed().as_secs_f64())
}

/// Count optimal moves. Seeding with the position index makes the result independent of thread count.
pub fn endgame_hits(library: Library, endgames: &[Position], budget: u32, threads: usize) -> usize {
    let threads = threads.min(endgames.len()).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    endgames
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .filter(|(i, e)| {
                            e.optimal(library.best_move(
                                &e.state(),
                                budget,
                                *i as u64,
                                Eval::Rollout,
                            ))
                        })
                        .count()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a search thread panicked"))
            .sum()
    })
}

/// The rate `k / n` and its 95 % Wilson score interval.
pub fn wilson(k: usize, n: usize) -> (f64, (f64, f64)) {
    let n = n.max(1) as f64;
    let p = k as f64 / n;
    let z = 1.96_f64;
    let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
    (p, (centre - half, centre + half))
}

/// The peak resident memory of this process in bytes, from `/proc/self/status`.
pub fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_local_measurements_carry_the_working_tree_marker() {
        let context = Context {
            commit: "abc1234+dirty".into(),
            date: String::new(),
            machine: String::new(),
        };
        for &library in Library::ALL {
            let record = context.record(library, "visits_per_second", 800, 1, 1.0, None);
            let ours = matches!(library, Library::Ours { .. });
            assert_eq!(record.dirty, ours);
            assert_eq!(record.commit, if ours { "abc1234" } else { "crates.io" });
        }
    }

    #[test]
    fn only_strength_records_store_the_number_of_solved_positions() {
        let context = Context {
            commit: "abc1234".into(),
            date: String::new(),
            machine: String::new(),
        };
        let library = Library::ALL[0];
        let speed = context.record(library, "visits_per_second", 800, 1, 1.0, None);
        let value = serde_json::to_value(&speed).unwrap();
        assert!(value.get("endgames").is_none());
        assert_eq!(serde_json::from_value::<Record>(value).unwrap(), speed);

        let rate = context.strength(library, 64, 3, 4);
        let mut value = serde_json::to_value(&rate).unwrap();
        assert_eq!(value["endgames"], 4);
        assert_eq!(rate.value, 75.0);
        assert_eq!(
            serde_json::from_value::<Record>(value.clone()).unwrap(),
            rate
        );
        value.as_object_mut().unwrap().remove("endgames");
        let legacy: Record = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.endgames, None);
    }

    #[test]
    fn the_wilson_interval_matches_a_known_value() {
        // 50 of 100: about 0.404 to 0.596.
        let (p, (low, high)) = wilson(50, 100);
        assert!((p - 0.5).abs() < 1e-12);
        assert!((low - 0.4038).abs() < 1e-3 && (high - 0.5962).abs() < 1e-3);
    }
}
