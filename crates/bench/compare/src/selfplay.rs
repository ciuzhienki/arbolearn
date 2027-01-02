//! Independent Othello games share a queue. Each game has its own seed and search state.

use crate::adapters::{Eval, Library, Session};
use crate::positions::{self, Position};
use crate::{Result, SEED};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct Game {
    decisions: Vec<Duration>,
    moves: Vec<u8>,
    lead: i32,
}

fn play(library: Library, opening: &Position, budget: u32, seed: u64, reuse: bool) -> Game {
    let mut board = opening.state();
    let mut legal = Vec::new();
    let mut decisions = Vec::new();
    let mut moves = Vec::new();
    let mut rng = arbolearn::rng::Rng::new(seed);
    let mut session = match (reuse, library) {
        (true, Library::Ours { interior, .. }) => {
            Some(Session::new(&board, budget, seed, interior))
        }
        _ => None,
    };
    while !board.is_over() {
        legal.clear();
        board.legal_moves(&mut legal);
        let start = (legal.len() > 1).then(Instant::now);
        let action = if let [forced] = legal.as_slice() {
            *forced
        } else if let Some(session) = &mut session {
            session.best_move(rng.next_u64())
        } else {
            library.best_move(&board, budget, rng.next_u64(), Eval::Rollout)
        };
        if let Some(session) = &mut session {
            session.advance(action);
        }
        if let Some(start) = start {
            decisions.push(start.elapsed());
            assert!(legal.contains(&action), "illegal self-play move");
        }
        moves.push(action);
        board.play(action);
    }
    Game {
        decisions,
        moves,
        lead: board.black_lead(),
    }
}

fn games(
    library: Library,
    workers: usize,
    openings: &[Position],
    budget: u32,
    reuse: bool,
    seed: u64,
) -> Vec<Game> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let work = || {
            let mut results = Vec::new();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(opening) = openings.get(index) else {
                    break;
                };
                results.push((
                    index,
                    play(
                        library,
                        opening,
                        budget,
                        seed.wrapping_add(index as u64),
                        reuse,
                    ),
                ));
            }
            results
        };
        let jobs: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
        let mut all: Vec<_> = jobs
            .into_iter()
            .flat_map(|job| job.join().expect("worker failed"))
            .collect();
        all.sort_unstable_by_key(|(index, _)| *index);
        all.into_iter().map(|(_, game)| game).collect()
    })
}

pub fn run(
    library: Library,
    workers: usize,
    count: usize,
    budget: u32,
    reuse: bool,
    trial: Option<u64>,
) -> Result<()> {
    if reuse && cfg!(arbolearn_legacy) {
        return Err("this snapshot predates Statistics::Extend".into());
    }
    if reuse && !matches!(library, Library::Ours { .. }) {
        return Err("--reuse requires mcts, mcts-puct or mcts-uct".into());
    }
    if workers == 0 || count < workers || budget == 0 {
        return Err("use a positive budget and one or more games per worker".into());
    }
    // All libraries get the same four-ply openings and handle forced moves without search.
    let seed = trial.unwrap_or(SEED);
    if trial.is_some() {
        // Exercise each path before the clock starts, on a separate opening.
        play(library, &positions::midgames(1, 56, 1)[0], budget, 1, reuse);
    }
    let openings = positions::midgames(count, 56, seed);
    let start = Instant::now();
    let results = games(library, workers, &openings, budget, reuse, seed);
    let seconds = start.elapsed().as_secs_f64();
    let mut times: Vec<_> = results
        .iter()
        .flat_map(|g| g.decisions.iter().copied())
        .collect();
    times.sort_unstable();
    let percentile_ms =
        |p: usize| times[(times.len() * p).div_ceil(100) - 1].as_secs_f64() * 1000.0;
    let moves: usize = results.iter().map(|g| g.moves.len()).sum();
    let draws = results.iter().filter(|g| g.lead == 0).count();
    println!(
        "{}",
        json!({
            "library": library.id(), "reuse": reuse, "workers": workers, "games": count, "budget": budget,
            "seed": seed, "seconds": seconds, "games_per_second": count as f64 / seconds,
            "decisions_per_second": times.len() as f64 / seconds, "decisions": times.len(),
            "forced": moves - times.len(), "draws": draws,
            "p50_ms": percentile_ms(50), "p95_ms": percentile_ms(95)
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_scheduling_does_not_change_games() {
        let openings = positions::midgames(5, 14, SEED);
        let traces = |workers, reuse| {
            games(Library::ALL[0], workers, &openings, 16, reuse, SEED)
                .into_iter()
                .map(|g| (g.moves, g.lead))
                .collect::<Vec<_>>()
        };
        for reuse in [false, true] {
            assert_eq!(traces(1, reuse), traces(3, reuse));
        }
        assert!(run(Library::Mctrust, 1, 1, 16, true, None).is_err());
    }
}
