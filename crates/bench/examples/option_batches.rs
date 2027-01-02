//! Measure the host overhead of variable-duration decisions. The synthetic controller and dynamics do constant work per step. Both paths include input copies, execution, and output disposal.

use arbolearn::rl::{
    Discrete, Step,
    options::{Call, Command, Controller, Input, Options, Outcome, Stop, Work},
};
use std::{convert::Infallible, hint::black_box, num::NonZeroUsize, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Plan = (usize, Stop);
type View = Discrete<Plan, usize>;
const MAX: usize = 128;
const WARMUPS: usize = 4;
const SAMPLES: usize = 31;

struct Repeat;

impl Controller<Plan> for Repeat {
    type Error = Infallible;

    fn offer(&self, _: &View, out: &mut Vec<usize>) {
        out.push(1);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, Plan>],
        out: &mut Vec<Command<usize>>,
    ) -> std::result::Result<(), Infallible> {
        out.extend(calls.iter().map(|request| {
            let (duration, stop) = request.observation.state;
            if request.elapsed < duration {
                Command::Act(0)
            } else if stop == Stop::Interrupted {
                Command::Interrupt
            } else {
                Command::Finish
            }
        }));
        Ok(())
    }
}

fn evaluate(
    batch: bool,
    actor: &mut Options<Repeat>,
    inputs: Vec<Input<Plan>>,
) -> Result<Vec<Outcome<View>>> {
    if batch {
        return Ok(actor.run_batch(inputs, |requests, rows| {
            rows.extend(
                requests
                    .iter()
                    .map(|r| Step::new(r.observation.clone(), 1.)),
            );
            Ok::<_, Infallible>(())
        })?);
    }
    inputs
        .into_iter()
        .map(|input| Ok(actor.run(input, |s, _| Ok::<_, Infallible>(Step::new(s.clone(), 1.)))?))
        .collect()
}

#[derive(Default)]
struct Measurements {
    calls: Work,
    times: Vec<f64>,
}

impl Measurements {
    fn report(&mut self, mode: &str, lanes: usize, method: &str) -> Result<()> {
        self.times.sort_unstable_by(f64::total_cmp);
        let percentile = |p: usize| -> Result<f64> {
            let index = (self.times.len() * p).div_ceil(100) - 1;
            Ok(*self.times.get(index).ok_or("empty sample")?)
        };
        let elapsed = self.times.iter().sum::<f64>();
        let steps = self.calls.environment_steps;
        let rate = steps as f64 * self.times.len() as f64 / elapsed;
        let median = percentile(50)? * 1e6;
        let tail = percentile(95)? * 1e6;
        println!(
            "{mode},{lanes},{method},{steps},{},{},{median:.3},{tail:.3},{rate:.0}",
            self.calls.controller_batches, self.calls.dynamics_batches
        );
        Ok(())
    }
}

fn compare(mode: &str, lanes: usize, layout: impl Fn(usize) -> Plan) -> Result<()> {
    let input = (0..lanes)
        .map(|lane| {
            let (steps, stop) = layout(lane);
            let action = usize::from(stop != Stop::Primitive);
            let input = Input::new(Discrete::new((steps, stop), [0]), action, lane as u64);
            Ok(if stop == Stop::Boundary {
                input.with_remaining(NonZeroUsize::new(steps).ok_or("zero horizon")?)
            } else {
                input
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let steps: usize = input.iter().map(|r| r.observation.state.0).sum();
    let repeats = 24_000usize.div_ceil(steps);
    let limit = NonZeroUsize::new(MAX).ok_or("limit")?;
    let actor = || Options::new(Repeat, 0.99, limit);
    let mut scalar = Measurements::default();
    let mut batch = Measurements::default();
    let mut reference = actor()?;
    let expected = evaluate(false, &mut reference, input.clone())?;
    let mut compact = actor()?;
    let actual = evaluate(true, &mut compact, input.clone())?;
    if actual != expected
        || compact.work().environment_steps != steps as u64
        || actual
            .iter()
            .enumerate()
            .any(|(i, row)| (row.info.duration.get(), row.info.stop) != layout(i))
    {
        return Err("inconsistent batch output or elapsed work".into());
    }
    scalar.calls = reference.work();
    batch.calls = compact.work();
    for sample in 0..WARMUPS + SAMPLES {
        for batched in [sample.is_multiple_of(2), !sample.is_multiple_of(2)] {
            let stats = if batched { &mut batch } else { &mut scalar };
            let mut run = actor()?;
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(evaluate(batched, &mut run, black_box(input.clone()))?);
            }
            let seconds = start.elapsed().as_secs_f64();
            if sample >= WARMUPS {
                stats.times.push(seconds / repeats as f64);
            }
        }
    }
    scalar.report(mode, lanes, "scalar")?;
    batch.report(mode, lanes, "batch")
}

fn main() -> Result<()> {
    println!(
        "mode,lanes,method,steps,controller_batches,dynamics_batches,median_us,p95_us,steps_per_second"
    );
    for lanes in [1, 32, 256, 1024] {
        compare("primitives", lanes, |_| (1, Stop::Primitive))?;
        compare("uniform", lanes, |_| (8, Stop::Finished))?;
        compare("staggered", lanes, |i| (1 + i % 32, Stop::Finished))?;
        compare("long-tail", lanes, |i| {
            if i.is_multiple_of(64) {
                (MAX, Stop::Limit)
            } else {
                (1, Stop::Finished)
            }
        })?;
        compare("mixed", lanes, |i| match i % 4 {
            0 => (1 + i % 23, Stop::Interrupted),
            1 => (1, Stop::Primitive),
            2 => (1 + i % 17, Stop::Boundary),
            _ => (1 + i % 31, Stop::Finished),
        })?;
    }
    Ok(())
}
