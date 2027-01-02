//! Pay for one Pendulum label at a time under a shared allowance.
//! Run with `cargo run -p arbolearn-validation --features tuning --example acquisition`.
#[path = "acquisition/feedback.rs"]
mod feedback;
#[path = "acquisition/task.rs"]
mod task;

use arbolearn::{rng::Rng, root::Reservation, sampled::WorkRoot};
use std::{num::NonZeroU64, time::Instant};
use task::{INPUT_COST, LABEL_COST, Model, Row, State, evaluate, features, input, label, labelled};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WARM: usize = 12;
const POOL: usize = 96;
const REVIEW: usize = 32;
const BUY: usize = 21;
const TEST: usize = 256;
const PENALTY: f64 = 0.25;
const SETUP: usize =
    (WARM + REVIEW + POOL) * INPUT_COST + POOL + (WARM + REVIEW) * LABEL_COST + WARM + REVIEW;
const BUDGET: usize = SETUP + BUY * (2 + POOL + LABEL_COST + WARM + BUY + REVIEW);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Random,
    Uncertain,
    Cycle,
    Zero,
    Adaptive,
    Calibrated(f64),
}

const RULES: [Rule; 5] = [
    Rule::Random,
    Rule::Uncertain,
    Rule::Cycle,
    Rule::Zero,
    Rule::Adaptive,
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pick {
    Random,
    Uncertain,
    Upper,
    Lower,
}

// These vectors contain public observations only. A selected row leaves the pool.
struct Pool {
    upper: Vec<State>,
    lower: Vec<State>,
}

impl Pool {
    fn new(mut rng: Rng) -> Result<Self> {
        let rows = (0..POOL)
            .map(|_| input(&mut rng))
            .collect::<Result<Vec<_>>>()?;
        let (upper, lower) = rows.into_iter().partition(|[cos, _, _]| *cos >= 0.);
        Ok(Self { upper, lower })
    }

    fn candidates(&self, pick: Pick) -> (&[State], &[State]) {
        match pick {
            Pick::Upper => (&self.upper, &[]),
            Pick::Lower => (&[], &self.lower),
            _ => (&self.upper, &self.lower),
        }
    }

    fn price(&self, pick: Pick) -> usize {
        let (a, b) = self.candidates(pick);
        let n = a.len() + b.len();
        if pick == Pick::Random { n.min(1) } else { n }
    }

    fn take(&mut self, pick: Pick, model: &Model, rng: &mut Rng, bill: &mut Bill) -> Result<State> {
        let (a, b) = self.candidates(pick);
        let i = if pick == Pick::Random {
            bill.draws += 1;
            rng.index(a.len() + b.len()).ok_or("empty pool")?
        } else {
            let mut best = None;
            for (i, &state) in a.iter().chain(b).enumerate() {
                bill.selection += 1;
                let p = model.probabilities(features(state))?;
                let confidence = p.into_iter().fold(0., f64::max);
                if best.is_none_or(|(_, old)| confidence < old) {
                    best = Some((i, confidence));
                }
            }
            best.ok_or("empty stratum")?.0
        };
        let split = a.len();
        Ok(if i < split {
            bill.upper += 1;
            self.upper.swap_remove(i)
        } else {
            self.lower.swap_remove(i - split)
        })
    }
}

#[derive(Debug, Default, PartialEq)]
struct Bill {
    inputs: usize,
    partitioned: usize,
    labels: usize,
    fit_rows: usize,
    reviews: usize,
    selection: usize,
    draws: usize,
    quotes: usize,
    upper: usize,
    regressions: usize,
    trace: Option<feedback::Trace>,
}

impl Bill {
    fn cost(&self) -> usize {
        self.inputs * INPUT_COST
            + self.partitioned
            + self.labels * LABEL_COST
            + self.fit_rows
            + self.reviews
            + self.selection
            + self.draws
            + self.quotes
    }
}

struct Trial {
    model: Model,
    training: Vec<Row>,
    validation: Vec<Row>,
    loss: f64,
    pool: Pool,
    rng: Rng,
}

fn fit(rows: &[Row], validation: &[Row], bill: &mut Bill) -> Result<(Model, f64)> {
    bill.fit_rows += rows.len();
    let model = Model::fit_classifier(rows.iter().copied(), PENALTY)?;
    bill.reviews += validation.len();
    let loss = evaluate(&model, validation)?.0;
    Ok((model, loss))
}

impl Trial {
    fn new(seed: u64, bill: &mut Bill) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let training = labelled(rng.fork(), WARM)?;
        let validation = labelled(rng.fork(), REVIEW)?;
        let pool = Pool::new(rng.fork())?;
        if let Some(trace) = &mut bill.trace {
            trace.upper = pool.upper.len();
        }
        bill.inputs += WARM + REVIEW + POOL;
        bill.partitioned += POOL;
        bill.labels += WARM + REVIEW;
        let (model, loss) = fit(&training, &validation, bill)?;
        Ok(Self {
            model,
            training,
            validation,
            loss,
            pool,
            rng: rng.fork(),
        })
    }

    fn quote(&self, pick: Pick, slots: usize) -> Option<NonZeroU64> {
        let selection = self.pool.price(pick);
        if selection == 0 {
            return None;
        }
        let work = slots + selection + LABEL_COST + self.training.len() + 1 + self.validation.len();
        NonZeroU64::new(work as u64)
    }

    fn buy(&mut self, pick: Pick, quotes: usize, bill: &mut Bill) -> Result<(NonZeroU64, f64)> {
        let before = bill.cost();
        bill.quotes += quotes;
        let state = self.pool.take(pick, &self.model, &mut self.rng, bill)?;
        bill.labels += 1;
        self.training.push(label(state)?);
        let (model, loss) = fit(&self.training, &self.validation, bill)?;
        let gain = self.loss - loss;
        if let Some(trace) = &mut bill.trace {
            trace.purchases.push((state, gain));
        }
        bill.regressions += usize::from(gain < 0.);
        self.model = model;
        self.loss = loss;
        let used = NonZeroU64::new((bill.cost() - before) as u64).ok_or("empty job")?;
        Ok((used, gain))
    }
}

fn train(seed: u64, rule: Rule, bill: &mut Bill) -> Result<(Model, f64)> {
    let mut remaining = BUDGET as u64;
    let setup = NonZeroU64::new(SETUP as u64).ok_or("empty setup")?;
    let reservation = Reservation::charge(&mut remaining, setup).ok_or("setup exceeds budget")?;
    let mut trial = Trial::new(seed, bill)?;
    let used = NonZeroU64::new(bill.cost() as u64).ok_or("missing setup charge")?;
    reservation.settle(used).ok_or("setup exceeded its quote")?;

    if matches!(rule, Rule::Adaptive | Rule::Zero | Rule::Calibrated(_)) {
        let mut root = WorkRoot::new([Pick::Upper, Pick::Lower], remaining);
        for _ in 0..BUY {
            // Reserve both quotes, refund the one skipped during initial coverage.
            let mut quotes = 0;
            let job = root
                .allocate(|&pick| {
                    quotes += 1;
                    trial.quote(pick, 2)
                })
                .ok_or("work root stopped before the label budget")?;
            let (used, gain) = trial.buy(*job.action(), quotes, bill)?;
            let credit = match rule {
                Rule::Adaptive => gain,
                Rule::Calibrated(scale) => gain / (scale + gain.abs()),
                _ => 0.,
            };
            job.settle(used, credit)?;
        }
        remaining = root.remaining();
    } else {
        for step in 0..BUY {
            let pick = match rule {
                Rule::Random => Pick::Random,
                Rule::Cycle if step.is_multiple_of(2) && !trial.pool.upper.is_empty() => {
                    Pick::Upper
                }
                Rule::Cycle if !step.is_multiple_of(2) && !trial.pool.lower.is_empty() => {
                    Pick::Lower
                }
                _ => Pick::Uncertain,
            };
            let quote = trial.quote(pick, 1).ok_or("empty pool")?;
            let job = Reservation::charge(&mut remaining, quote).ok_or("job exceeds budget")?;
            let (used, _) = trial.buy(pick, 1, bill)?;
            job.settle(used).ok_or("job exceeded its quote")?;
        }
    }
    if bill.cost() as u64 + remaining != BUDGET as u64 || trial.training.len() != WARM + BUY {
        return Err("acquisition budget mismatch".into());
    }
    Ok((trial.model, trial.loss))
}

fn panel(seed: u64) -> Result<usize> {
    let runs = RULES.map(|rule| {
        let mut bill = Bill::default();
        let start = Instant::now();
        let frozen = train(seed, rule, &mut bill);
        (rule, bill, frozen, start.elapsed().as_micros())
    });
    // No training or acquisition function receives this stream or these labels.
    let start = Instant::now();
    let test = labelled(Rng::new((1 << 40) + seed), TEST)?;
    let shared_us = start.elapsed().as_micros();
    let mut failed = 0;
    for (rule, b, frozen, train_us) in runs {
        let start = Instant::now();
        let result = frozen.and_then(|(model, review)| {
            let (loss, accuracy) = evaluate(&model, &test)?;
            Ok((review, loss, accuracy))
        });
        let test_us = start.elapsed().as_micros();
        let outcome = match result {
            Ok((review, loss, accuracy)) => format!("ok,{review},{loss},{accuracy},{TEST}"),
            Err(error) => {
                failed += 1;
                eprintln!("seed={seed} rule={rule:?} failed with {error}");
                "failed,NA,NA,NA,NA".to_string()
            }
        };
        println!(
            "{seed},{rule:?},{outcome},{},{},{},{},{},{},{},{},{},{},{},{train_us},{TEST},{},{shared_us},{test_us}",
            b.inputs,
            b.labels,
            b.labels * LABEL_COST,
            b.fit_rows,
            b.reviews,
            b.selection,
            b.draws,
            b.quotes,
            b.upper,
            b.regressions,
            b.cost(),
            TEST * (INPUT_COST + LABEL_COST)
        );
    }
    Ok(failed)
}

fn main() -> Result<()> {
    let seeds = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => 0..8,
        [flag] if flag == "--held-out" => 40_000..40_032,
        [flag] if flag == "--feedback" => return feedback::run(),
        _ => return Err("expected --held-out, --feedback or no arguments".into()),
    };
    println!(
        "seed,rule,status,review_loss,test_loss,accuracy,test_predictions,inputs,labels,teacher_steps,fit_rows,review_predictions,selection_predictions,draws,quotes,upper_bought,regressions,work,train_us,test_labels,shared_test_work,shared_test_us,test_us"
    );
    let mut failed = 0;
    for seed in seeds {
        failed += panel(seed)?;
    }
    if failed != 0 {
        return Err(format!("{failed} failed schedules").into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "acquisition/tests.rs"]
mod tests;
