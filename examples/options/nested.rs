//! One shared allowance for outer search, option dynamics, and inner search. With a one-edge horizon each legal action needs at most one cached prediction per root.

use super::{CORRIDOR, GAMMA, Result, VISITS, View};
use arbolearn::rl::{
    Policy, Step,
    mdp::Mdp,
    options::{Call, Input, Options, PolicyOption, Stop},
    planning::{Deterministic, FiniteModel, Measured, Planner},
};
use arbolearn::rng::Rng;
use arbolearn::root::Reservation;
use arbolearn::search::Noise;
use arbolearn_envs::FrozenLake;
use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

const MAX_STEPS: u64 = 3;

#[derive(Debug)]
struct Trace {
    quoted: u64,
    used: u64,
    stop: Option<Stop>,
    cap: u64,
    inner_roots: usize,
    inner_expansions: usize,
    outer_expansions: usize,
    simulated: u64,
}

fn view(model: &Mdp, state: usize) -> Result<View> {
    Ok(View::new(state, model.legal(state).ok_or("state")?))
}

fn plan(
    remaining: &mut u64,
    task: &Mdp,
    estimates: &[f64],
    interrupt_after: Option<u64>,
) -> Result<Option<Trace>> {
    let width = task.actions().min(VISITS as usize) as u64;
    // Pay for scheduling, one outer root, and one outer edge plus a dynamics call per primitive. An option adds one outer edge and per step one inner root, its expansions, and one dynamics call.
    let base = 2 + 2 * width;
    let per_step = 2 + width;
    let cap = (remaining.saturating_sub(base + 1) / per_step).min(MAX_STEPS);
    let quote = NonZeroU64::new(base + u64::from(cap > 0) + cap * per_step).ok_or("empty quote")?;
    let Some(job) = Reservation::charge(remaining, quote) else {
        return Ok(None);
    };
    let quoted = job.cost().get();
    let model = FiniteModel::new(task, GAMMA, Some(estimates))?;
    let mut inner = Planner::new(Measured::new(model), VISITS);
    inner.spec.noise = Noise::Zero;
    let depth = NonZeroU32::new(1).ok_or("depth")?;
    let duration = NonZeroUsize::new(cap as usize).unwrap_or(NonZeroUsize::MIN);
    let signal = Arc::new(AtomicBool::new(false));
    let mut stop = None;
    let (counts, work) = {
        // Inner search receives only primitive slots, so it cannot call itself.
        let actor = PolicyOption {
            id: task.actions(),
            policy: inner.recurrent().with_horizon(depth),
            initiate: |_: &View| cap > 0,
            terminate: |_: &Call<'_, usize>| false,
        };
        let mut options = Options::new(actor, GAMMA, duration)?.with_interrupt(signal.clone());
        let start = options.menu(view(task, 8)?)?;
        let outer_counts = {
            let mut dynamics = Rng::new(13);
            let simulate = |s: &usize, a: usize| -> Result<Step<View>> {
                let input = Input::new(view(task, *s)?, a, 11);
                let mut elapsed = 0;
                let result = options.run(input, |s, command| {
                    let step = task.sample(s.state, *command, &mut dynamics)?;
                    elapsed += 1;
                    if a == task.actions() && interrupt_after == Some(elapsed) {
                        signal.store(true, Ordering::Relaxed);
                    }
                    Ok::<_, arbolearn::rl::mdp::Error>(step)
                })?;
                if a == task.actions() {
                    stop = Some(result.info.stop);
                }
                let mut next = result.next;
                next.observation = options.menu(next.observation)?;
                Ok(next)
            };
            let model = Deterministic::new(GAMMA, simulate, |_| 0.)?;
            let mut outer = Planner::new(Measured::new(model), VISITS);
            outer.spec.noise = Noise::Zero;
            let decision = outer
                .recurrent()
                .with_horizon(depth)
                .act(&start, &mut Rng::new(7))?;
            if cap == MAX_STEPS && interrupt_after.is_none() {
                assert_eq!(decision.action, task.actions());
            }
            outer.evaluator.counts()
        };
        (outer_counts, options.work())
    };
    let inside = inner.evaluator.counts();
    assert!(counts.recurrent_rows as u64 <= width + u64::from(cap > 0));
    assert!(inside.initial_rows as u64 <= cap);
    assert!(inside.recurrent_rows as u64 <= inside.initial_rows as u64 * width);
    let used = 1
        + work.environment_steps
        + (counts.initial_rows
            + counts.recurrent_rows
            + inside.initial_rows
            + inside.recurrent_rows) as u64;
    job.settle(NonZeroU64::new(used).ok_or("empty charge")?)
        .ok_or("plan exceeded quote")?;
    Ok(Some(Trace {
        quoted,
        used,
        stop,
        cap,
        outer_expansions: counts.recurrent_rows,
        simulated: work.environment_steps,
        inner_roots: inside.initial_rows,
        inner_expansions: inside.recurrent_rows,
    }))
}

fn scene() -> Result<(Mdp, Vec<f64>)> {
    let task = FrozenLake::new(&[CORRIDOR], 1., 64)?.model()?;
    let estimates = task.value_iteration(GAMMA, 0., 32)?;
    Ok((task, estimates.values))
}

pub(super) fn run() -> Result<()> {
    let (task, estimates) = scene()?;
    for interrupt in [None, Some(1)] {
        let mut remaining = 29;
        let mut charged = 0;
        while let Some(trace) = plan(&mut remaining, &task, &estimates, interrupt)? {
            let Trace {
                quoted,
                used,
                stop,
                cap,
                inner_roots,
                inner_expansions,
                outer_expansions,
                simulated,
            } = trace;
            charged += used;
            println!(
                "nested cap {cap}, {stop:?}, {outer_expansions} outer expansions, {simulated} simulated steps, {inner_roots} inner roots, {inner_expansions} inner expansions, {used}/{quoted} charges, {remaining} left"
            );
        }
        assert_eq!(charged + remaining, 29);
    }
    Ok(())
}

#[test]
fn smaller_allowances_shorten_the_option_then_remove_it_from_the_menu() -> Result<()> {
    let (task, estimates) = scene()?;
    for budget in 0..=30 {
        let mut remaining = budget;
        let trace = plan(&mut remaining, &task, &estimates, None)?;
        if budget < 10 {
            assert!(trace.is_none());
            assert_eq!(remaining, budget);
            continue;
        }
        let trace = trace.ok_or("no allocation")?;
        let cap = budget.saturating_sub(11) / 6;
        assert_eq!(trace.cap, cap);
        assert_eq!(trace.inner_roots as u64, cap);
        assert_eq!(trace.used + remaining, budget);
        assert!(trace.used <= trace.quoted);
        assert_eq!(
            trace.stop,
            match cap {
                0 => None,
                3 => Some(Stop::Boundary),
                _ => Some(Stop::Limit),
            }
        );
    }
    Ok(())
}

#[test]
fn interrupted_inner_search_refunds_the_next_outer_root() -> Result<()> {
    let (task, estimates) = scene()?;
    let mut remaining = 29;
    let first = plan(&mut remaining, &task, &estimates, Some(1))?.ok_or("first root")?;
    assert_eq!(first.stop, Some(Stop::Interrupted));
    assert_eq!((first.quoted, first.used, remaining), (29, 17, 12));
    let next = plan(&mut remaining, &task, &estimates, None)?.ok_or("refunded root")?;
    assert_eq!((next.cap, next.used, remaining), (0, 10, 2));
    assert!(plan(&mut remaining, &task, &estimates, None)?.is_none());
    Ok(())
}
