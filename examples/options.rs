//! Discover a traversal option from search on ice. Transfer its state and action coordinates to the safe row above a cliff. Finally run an outer search that calls a bounded inner search as an option.

use arbolearn::rl::{
    Env,
    options::{Input, Options, Skills, Work},
};
use arbolearn::rng::Rng;
use arbolearn_envs::CliffWalking;
use std::num::NonZeroUsize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[path = "options/adapt.rs"]
mod adapt;
#[path = "options/nested.rs"]
mod nested;
#[path = "options/observed.rs"]
mod observed;
#[path = "common/paired.rs"]
mod paired;
#[path = "common/transfer.rs"]
mod source;
use source::{CORRIDOR, GAMMA, VISITS, View, aligned, discover};

fn transfer(
    skills: &Skills<usize>,
    mut task: CliffWalking,
    enabled: bool,
    seed: u64,
) -> Result<(f64, Work)> {
    let mut options = Options::new(skills, GAMMA, NonZeroUsize::new(32).ok_or("limit")?)?;
    let mut rng = Rng::new(seed);
    let mut state = aligned(task.reset(&mut rng)?);
    let mut score = 0.;
    let mut remaining = 512;
    loop {
        let fallback = match state.state {
            0..=10 => 2, // cross the safe row
            48 => 3,     // leave the start
            _ => 1,      // return from higher ground or enter the goal
        };
        let action = if enabled {
            let menu = options.menu(state.clone())?;
            menu.actions
                .into_iter()
                .find(|a| *a >= 4)
                .unwrap_or(fallback)
        } else {
            fallback
        };
        let choice = Input::new(state, action, seed)
            .with_remaining(NonZeroUsize::new(remaining).ok_or("time")?);
        let out = options.run(choice, |_, a| {
            task.step(&(3 - *a), &mut rng)
                .map(|row| row.map_observation(aligned))
        })?;
        remaining -= out.info.duration.get();
        score += out.info.reward_sum;
        if out.next.end.done() {
            return Ok((score, options.work()));
        }
        state = out.next.observation;
    }
}

fn compare(skills: &Skills<usize>, name: &str, task: CliffWalking) -> Result<()> {
    let mut before = 0;
    let mut after = 0;
    let mut checks = 0;
    let mut total = 0.;
    // Held-out lanes use identical primitive time limits and environment random streams.
    for seed in 500..532 {
        let (base, raw) = transfer(skills, task.clone(), false, seed)?;
        let (score, work) = transfer(skills, task.clone(), true, seed)?;
        assert_eq!(score, base);
        assert_eq!(work.environment_steps, raw.environment_steps);
        before += raw.decisions;
        after += work.decisions;
        checks += work.controller_queries;
        total += score;
    }
    assert!(after < before);
    println!(
        "{name} mean reward {}, {before} environment steps, decisions {before} -> {after}, {checks} controller checks",
        total / 32.
    );
    Ok(())
}

fn main() -> Result<()> {
    let (skills, paths, counts) = discover()?;
    match std::env::args().nth(1).as_deref() {
        Some("--observed") => return observed::run(&skills, observed::Panel::Development),
        Some("--held-out") => return observed::run(&skills, observed::Panel::HeldOut),
        Some("--refits") => return observed::run(&skills, observed::Panel::Refits),
        Some("--oracle") => return observed::run(&skills, observed::Panel::Oracle),
        Some("--confirmation") => return observed::run(&skills, observed::Panel::Confirmation),
        Some("--attribution") => {
            return observed::run(&skills, observed::Panel::Attribution { model: false });
        }
        Some(
            mode @ ("--estimate-mc"
            | "--estimate-model"
            | "--estimate-clock"
            | "--estimate-clock-held"
            | "--estimate-continuation"
            | "--estimate-continuation-held"),
        ) => {
            let timing = match std::env::args().nth(2).as_deref() {
                Some("--timing") => true,
                Some("--attribution") if mode == "--estimate-model" => {
                    return observed::run(&skills, observed::Panel::Attribution { model: true });
                }
                None => false,
                _ => return Err("expected --timing or no further arguments".into()),
            };
            let panel = match mode {
                "--estimate-mc" | "--estimate-model" => observed::Panel::Estimate {
                    model: mode == "--estimate-model",
                    timing,
                },
                "--estimate-clock" | "--estimate-clock-held" => observed::Panel::Clock {
                    held: mode.ends_with("-held"),
                    timing,
                },
                _ => observed::Panel::Continuation {
                    held: mode.ends_with("-held"),
                    timing,
                },
            };
            return observed::run(&skills, panel);
        }
        None => {}
        _ => {
            return Err(
                "options [--observed | --held-out | --refits | --oracle | --confirmation | --attribution | (--estimate-mc | --estimate-model) [--timing]]".into(),
            );
        }
    }
    println!(
        "source paths {}, learned options {}, search roots {}, model expansions {}",
        paths,
        skills.entries().len(),
        counts.initial_rows,
        counts.recurrent_rows
    );
    compare(&skills, "cliff", CliffWalking::default())?;
    compare(&skills, "slippery cliff", CliffWalking::slippery())?;
    adapt::compare(&skills)?;
    nested::run()
}
