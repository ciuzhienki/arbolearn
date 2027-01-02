//! Search, execute, and replan in a continuous control problem.
//! Arguments are batch size, visits per decision, horizon and repeats.
//! With `--features cuda` only the final action history returns to the CPU.

#![allow(clippy::indexing_slicing)]

#[cfg(feature = "cuda")]
#[path = "feedback/device.rs"]
mod device;
use arbolearn_device::{Config, Dynamics, Request};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Control;

#[cfg_attr(feature = "cuda", cube)]
fn predict(x: f64, t: f64) -> (f64, f64, f64) {
    let logit = x * 0.25;
    let peak = logit.abs();
    (0.25 * t, (logit - peak).exp(), (-logit - peak).exp())
}

#[cfg_attr(feature = "cuda", cube)]
fn advance(x: f64, t: f64, action: usize) -> (f64, f64, f64) {
    let sign = 2. * action as f64 - 1.;
    ((x + sign) * 0.5, t * 0.5, -sign * x)
}

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Control {
    fn step(
        request: Request,
        _parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        let (x, t, r) = advance(parent[0], parent[1], request.action);
        child[0] = x;
        child[1] = t;
        reward[0] = r;
        let (v, a, b) = predict(x, t);
        value[0] = v;
        prior[0] = a;
        prior[1] = b;
        (0usize, 0.875)
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu(initial: &[[f64; 2]], cfg: Config, turns: usize, workers: usize) -> Result<Vec<i64>> {
    use arbolearn_device::{Prediction, Recurrent, Root};
    let mut states = initial.to_vec();
    let roots: Vec<_> = (0..states.len()).map(Root::new).collect();
    let mut actions = Vec::with_capacity(roots.len() * turns);
    for turn in 0..turns {
        let inputs = states
            .iter()
            .map(|&[x, t]| {
                let (v, a, b) = predict(x, t);
                Prediction {
                    state: vec![x, t],
                    player: 0,
                    chance: false,
                    value: vec![v],
                    priors: vec![Some(a), Some(b)],
                }
            })
            .collect::<Vec<_>>();
        let model = Recurrent::<Control>::new(&inputs, Vec::new())?;
        let choices = model.search_actions(&roots, cfg, workers)?;
        if turn + 1 < turns {
            for (s, &a) in states.iter_mut().zip(&choices) {
                let (x, t, _) = advance(s[0], s[1], usize::try_from(a)?);
                *s = [x, t];
            }
        }
        actions.extend(choices);
    }
    Ok(actions)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let rows: usize = args.next().as_deref().unwrap_or("256").parse()?;
    let budget: u32 = args.next().as_deref().unwrap_or("16").parse()?;
    let turns: usize = args.next().as_deref().unwrap_or("8").parse()?;
    let repeats: usize = args.next().as_deref().unwrap_or("7").parse()?;
    if args.next().is_some()
        || rows == 0
        || turns == 0
        || repeats == 0
        || rows
            .checked_mul(turns)
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("expected batch, visits, positive horizon, and positive repeats".into());
    }
    let cfg = Config {
        budget,
        max_depth: Some(24),
        ..Config::default()
    };
    let width = rows.next_power_of_two() as f64;
    let initial = (0..rows)
        .map(|i| [(2 * i + 1) as f64 / width - 1., 1.])
        .collect::<Vec<_>>();
    let started = Instant::now();
    #[cfg(feature = "cuda")]
    let (backend, mut run) = ("cuda", device::prepare(initial, cfg, turns)?);
    #[cfg(not(feature = "cuda"))]
    let (backend, run) = {
        let workers = std::thread::available_parallelism()?.get();
        ("cpu", move || cpu(&initial, cfg, turns, workers))
    };
    let prepared = Instant::now();
    let actions = run()?;
    let setup_ms = (prepared - started).as_secs_f64() * 1e3;
    let first_ms = started.elapsed().as_secs_f64() * 1e3;
    if actions.len() != rows * turns || actions.iter().any(|&a| a != 0 && a != 1) {
        return Err("expected a binary action on every turn".into());
    }
    let mut elapsed = Vec::new();
    for _ in 0..repeats {
        let start = Instant::now();
        let next = run()?;
        elapsed.push(start.elapsed().as_secs_f64() * 1e3);
        if next != actions {
            return Err("replaying the same initial states changed the actions".into());
        }
    }
    let json = serde_json::json!({
        "backend": backend, "rows": rows, "budget": budget, "turns": turns,
        "setup_ms": setup_ms, "first_ms": first_ms, "warm_ms": elapsed, "actions": actions,
    });
    println!("{json}");
    Ok(())
}
