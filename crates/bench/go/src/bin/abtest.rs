//! Games on 9 by 9 Go in pairs that share a random opening with colors swapped (`docs/verification.md`, Go measurements and baselines). Search players use equal visit budgets and random playouts.
//!
//! `--compare keys` (default) plays the graph against a tree. `root` uses the interior rule at the root against sequential halving. `extend` switches to the interior rule halfway through the budget. `widening` compares progressive widening against the full action set. `random` checks a setting against random legal moves that fill no own eye. The first setting is the one scored.
//!
//! `--compare same` runs an A/A control with different engine seeds. The summary also labels identical settings reached through other comparisons, such as `--compare root --candidates 0` and `--compare extend --visits 0`.
//!
//! Options include `--pairs N` (200), `--visits N` (800), `--opening N` plies (6, less than the game limit of 243), `--packet N` (positive, default one), `--seed N`, `--uct` or `--puct`, `--candidates N` (16, zero to apply the interior rule at the root), `--widening`, `--jitter` and `--pairs-out` to print each pair.

use arbolearn::game::Game;
use arbolearn::rng::Rng;
use arbolearn::search::Error;
use arbolearn_go::engine::{Engine, GoState, Keyless, Settings};
use arbolearn_go::go::{Color, Go, PASS};
use arbolearn_go::options::Options;
use std::sync::atomic::{AtomicBool, Ordering};

const GAME_LIMIT: u32 = 3 * 81;
type Pair = (u64, f64, f64);

/// A random opening of `plies` legal moves that fill no own eye.
fn opening(plies: u32, rng: &mut Rng) -> Go {
    #[expect(
        clippy::expect_used,
        reason = "The benchmark uses a fixed valid board size and finite komi."
    )]
    let mut go = Go::new(9, 7.5).expect("valid fixed Go configuration");
    let mut moves = Vec::new();
    for _ in 0..plies {
        moves.clear();
        go.legal_actions(&mut moves);
        moves.retain(|&m| m != PASS && go.is_legal(m) && !go.board().is_eye(go.color_to_move(), m));
        if let Some(&mv) = moves.get((rng.next_u64() % moves.len().max(1) as u64) as usize) {
            go.play(mv);
        }
    }
    go
}

/// Plays one game from `start` and returns the score for Black.
fn play<B: GoState, W: GoState>(
    start: &Go,
    black: &mut Engine<B>,
    white: &mut Engine<W>,
) -> Result<f32, Error> {
    black.reset(start.clone());
    white.reset(start.clone());
    let mut go = start.clone();
    // A game that runs past three moves per point is scored where it stands.
    while !go.is_over() && go.ply() < GAME_LIMIT {
        let color = go.color_to_move();
        let mv = match color {
            Color::Black => black.genmove(color),
            Color::White => white.genmove(color),
        }?;
        if !go.is_legal(mv) {
            return Err(Error::IllegalAction);
        }
        go.play(mv);
        let accepted = match color {
            Color::Black => white.play(color, mv),
            Color::White => black.play(color, mv),
        };
        if !accepted {
            return Err(Error::IllegalAction);
        }
    }
    Ok(go.score())
}

/// Both games must complete for an opening to count.
fn play_pair<G: GoState>(
    start: &Go,
    first: Settings,
    second: Settings,
) -> Result<(f64, f64), Error> {
    let mut a = Engine::<Go>::new(start.clone(), first);
    let mut b = Engine::<G>::new(start.clone(), second);
    let win = |score: f32| {
        if score > 0.0 {
            1.0
        } else if score < 0.0 {
            0.0
        } else {
            0.5
        }
    };
    Ok((
        win(play(start, &mut a, &mut b)?),
        1.0 - win(play(start, &mut b, &mut a)?),
    ))
}

/// The seed of one engine of one pair, so that `--seed` changes the engines as well as the openings.
fn engine_seed(seed: u64, index: u64) -> u64 {
    seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ index
}

/// Stop the other workers between pairs and withhold all scores on any error.
fn run_pairs(
    first: Settings,
    second: Settings,
    keyless: bool,
    pairs: u64,
    plies: u32,
) -> Result<Vec<Pair>, String> {
    let simulate = if keyless {
        play_pair::<Keyless>
    } else {
        play_pair::<Go>
    };
    let threads = pairs.min(std::thread::available_parallelism().map_or(4, |n| n.get()) as u64);
    let seed = first.seed;
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let stop = &stop;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || -> Result<Vec<Pair>, String> {
                    let mut out = Vec::new();
                    for pair in (t..pairs).step_by(threads as usize) {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(pair));
                        let start = opening(plies, &mut rng);
                        let (black, white) = simulate(
                            &start,
                            Settings {
                                seed: engine_seed(seed, 2 * pair),
                                ..first
                            },
                            Settings {
                                seed: engine_seed(seed, 2 * pair + 1),
                                ..second
                            },
                        )
                        .map_err(|error| {
                            stop.store(true, Ordering::Relaxed);
                            format!("search failed in pair {} ({error})", pair + 1)
                        })?;
                        out.push((pair, black, white));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut results = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(rows) => results.extend(rows?),
                Err(error) => std::panic::resume_unwind(error),
            }
        }
        Ok(results)
    })
}

fn main() {
    if let Err(message) = run() {
        eprintln!("abtest: {message}");
        std::process::exit(2);
    }
}

fn pair_count(args: &mut Options) -> Result<u64, String> {
    let pairs: u64 = args.option("--pairs", 200)?;
    if pairs == 0 {
        return Err("specify at least one pair".into());
    }
    // The complete results vector must be representable, as must both engine indices and the game count (twice the number of pairs).
    if !usize::try_from(pairs).is_ok_and(|n| std::alloc::Layout::array::<Pair>(n).is_ok()) {
        return Err("--pairs exceeds the maximum result size".into());
    }
    Ok(pairs)
}

fn run() -> Result<(), String> {
    let mut args = Options::parse(std::env::args().skip(1))?;
    let pairs = pair_count(&mut args)?;
    let plies: u32 = args.option("--opening", 6)?;
    if plies >= GAME_LIMIT {
        return Err(format!(
            "--opening must leave a move before ply {GAME_LIMIT}"
        ));
    }
    let compare = args.option("--compare", "keys".to_string())?;
    let pairs_out = args.flag("--pairs-out")?;
    let base = args.search(Settings {
        seed: 1,
        sample_plies: 0,
        ..Settings::default()
    })?;
    let visits = base.visits;
    // The setting under test and its reference; seeds are set per game.
    let (first, second) = match compare.as_str() {
        "root" => (
            Settings {
                candidates: 0,
                ..base
            },
            base,
        ),
        "extend" => (
            Settings {
                visits: visits / 2,
                extend: visits - visits / 2,
                ..base
            },
            base,
        ),
        "widening" => (
            Settings {
                progressive_widening: true,
                ..base
            },
            Settings {
                progressive_widening: false,
                ..base
            },
        ),
        "keys" | "same" => (base, base),
        "random" => (
            base,
            Settings {
                random: true,
                ..base
            },
        ),
        other => {
            return Err(format!(
                "unknown comparison {other}. Use keys, root, extend, widening, random or same."
            ));
        }
    };
    // With keys the two engines use different state representations even when all search settings agree. Seeds are assigned inside each pair.
    let keyless = compare == "keys";
    let control = if !keyless && first == second {
        if compare != "same" {
            eprintln!(
                "abtest: {compare} selects identical settings for both players (A/A control)"
            );
        }
        " A/A control with identical settings and different seeds."
    } else {
        ""
    };
    let mut results = run_pairs(first, second, keyless, pairs, plies)?;
    if pairs_out {
        // The row for an opening must be the same across machines with different thread counts.
        results.sort_unstable_by_key(|p| p.0);
        for &(_, a, b) in &results {
            println!("pair {a} {b}");
        }
    }
    let games = 2 * results.len();
    let scores: Vec<f64> = results.iter().map(|&(_, a, b)| (a + b) / 2.0).collect();
    let rate = scores.iter().sum::<f64>() / scores.len() as f64;
    let interval = match pair_interval(&scores, rate) {
        Some((low, high)) => format!("95 % interval {:.1} to {:.1} %", 100.0 * low, 100.0 * high),
        None => "no interval from identical pair scores".to_owned(),
    };
    let black_wins = results.iter().map(|&(_, a, b)| a + (1.0 - b)).sum::<f64>() / games as f64;
    println!(
        "{games} games at {visits} visits, comparison {compare}.{control} The first setting wins {:.1} % ({interval}). Black wins {:.1} %.",
        100.0 * rate,
        100.0 * black_wins
    );
    Ok(())
}

/// The independent observations are the pair scores. A normal interval needs observed variation.
fn pair_interval(scores: &[f64], mean: f64) -> Option<(f64, f64)> {
    if scores.len() < 2 {
        return None;
    }
    let n = scores.len() as f64;
    let var = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let half = 1.96 * (var / n).sqrt();
    (half > 0.0).then(|| ((mean - half).max(0.0), (mean + half).min(1.0)))
}

#[test]
fn a_failed_search_invalidates_the_match_on_both_tree_types() {
    let first = Settings {
        random: true,
        ..Settings::default()
    };
    let second = Settings {
        interior: arbolearn::search::Interior::Uct { c: -1.0 },
        ..Settings::default()
    };
    for keyless in [false, true] {
        let result = run_pairs(first, second, keyless, 3, 0);
        assert!(result.is_err_and(|message| message.contains("search failed in pair")));
    }
}

#[test]
fn invalid_pair_counts_never_start_a_default_match() -> Result<(), String> {
    for line in [
        "--pairs",
        "--pairs many",
        "--pairs -1",
        "--pairs 0",
        "--pairs 18446744073709551615",
    ] {
        let mut args = Options::parse(line.split_whitespace().map(str::to_owned))?;
        assert!(pair_count(&mut args).is_err(), "{line}");
    }
    Ok(())
}

#[test]
fn small_matches_never_report_an_impossible_win_rate() {
    assert_eq!(pair_interval(&[1.0], 1.0), None);
    assert_eq!(pair_interval(&[0.5, 0.5], 0.5), None);
    assert_eq!(pair_interval(&[0.0, 1.0], 0.5), Some((0.0, 1.0)));
    let scores = [1.0, 0.5, 1.0, 0.5];
    assert_eq!(pair_interval(&scores, 0.75).map(|(_, hi)| hi), Some(1.0));
}
