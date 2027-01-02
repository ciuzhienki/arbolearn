//! Tune batch size and learning rate on independent validation rows.
//! Run with `cargo run -p arbolearn-validation --features tuning --example supervised`.
//! A fixed learner sees every training row drawn by the search, including
//! rejected fits. Only the search pays for screening and confirmation.
use arbolearn::{
    learning::{evaluate, split, train_batches},
    rng::Rng,
    root::PairedSamples,
    utility::GeneralSum,
};
use arbolearn_validation::{
    PairedGate, Stop,
    tuning::{Tuner, Updates},
};
use std::num::NonZeroUsize;

const TRAIN: usize = 256;
const SCREEN: usize = 128;
const PAIRS: usize = 256;
const TEST: usize = 1024;

struct Example {
    x: f64,
    y: bool,
}

#[derive(Clone, Copy, Default)]
struct Logit {
    weight: f64,
    draws: usize,
}

impl Logit {
    fn probability(self, x: f64) -> f64 {
        1. / (1. + (-self.weight * x).exp())
    }

    fn brier(&self, row: &Example) -> f64 {
        (self.probability(row.x) - f64::from(row.y)).powi(2)
    }
}

fn draws(a: Updates) -> usize {
    a.steps.get() * a.batch_size.get()
}

// Candidates from Updates::candidates fit the draw cap. Compare the same
// training prefix under different batch sizes and learning rates.
fn menu(center: Updates, rows: NonZeroUsize, cap: NonZeroUsize) -> Vec<Updates> {
    let mut actions = center.candidates(rows, cap);
    if let Some(base) = actions.first().copied() {
        actions.retain(|a| {
            a.refresh == base.refresh && a.reanalyze == base.reanalyze && draws(*a) == draws(base)
        });
    }
    actions
}

fn train(original: &Logit, action: Updates, training: &[&Example]) -> Result<Logit, &'static str> {
    let mut candidate = *original;
    // All training state belongs to this candidate. A failed step or
    // a rejected model leaves the deployed checkpoint unchanged.
    let mut learner = |batch: &[&Example]| {
        let grad = batch
            .iter()
            .map(|row| (candidate.probability(row.x) - f64::from(row.y)) * row.x)
            .sum::<f64>()
            / batch.len() as f64;
        let weight = candidate.weight - action.rate * grad;
        if !weight.is_finite() {
            return Err("non-finite update");
        }
        candidate.draws += batch.len();
        candidate.weight = weight;
        Ok(())
    };
    let rows = training.get(..draws(action)).ok_or("short training data")?;
    for update in train_batches(&mut learner, rows.iter().copied(), action.batch_size) {
        update?;
    }
    Ok(candidate)
}

fn examples(seed: u64, count: usize) -> Vec<Example> {
    let mut rng = Rng::new(seed);
    let truth = Logit {
        weight: 5.,
        ..Logit::default()
    };
    (0..count)
        .map(|_| {
            let x = 2. * rng.open01() - 1.;
            Example {
                x,
                y: rng.open01() < truth.probability(x),
            }
        })
        .collect()
}

// One permutation of independent examples. For correlated observations,
// assign whole groups to partitions before creating any training batches.
fn partitions(data: &[Example]) -> Option<[Vec<&Example>; 4]> {
    let (mut training, test) = split(data, TEST, &mut Rng::new(12))?;
    if training.len() < TRAIN + SCREEN + PAIRS {
        return None;
    }
    let confirmation = training.split_off(TRAIN + SCREEN);
    let screening = training.split_off(TRAIN);
    Some([training, screening, confirmation, test])
}

#[derive(Default)]
struct Study {
    tuned: Logit,
    fixed: Logit,
    draws: usize,
    screened: usize,
    pairs: usize,
    retired: usize,
}

fn compare<'a>(
    mut training: Vec<&Example>,
    screening: &[&'a Example],
    mut confirmation: &[&'a Example],
) -> Result<Study, Box<dyn std::error::Error>> {
    let rows = NonZeroUsize::try_from(training.len())?;
    let max_batch = NonZeroUsize::try_from(64_usize)?;
    let pairs = NonZeroUsize::try_from(PAIRS)?;
    let mut tuner = Tuner::new(
        PairedGate::new(0.0..=1.0, 0.05)?,
        u32::try_from(screening.len())?,
        pairs,
        17,
    );
    let mut study = Study::default();
    let fixed = Updates::start(1., rows, max_batch).ok_or("invalid initial rate")?;
    let mut center = fixed;
    let mut order = Rng::new(13);
    while confirmation.len() >= pairs.get() {
        // Every proposal and every matching fixed block see the same order.
        order.shuffle(&mut training);
        let choices = menu(center, rows, max_batch);
        let trial = tuner.run_on(
            &study.tuned,
            &choices,
            screening,
            &mut confirmation,
            |model, &action, _| {
                let candidate = train(model, action, &training)?;
                study.draws += candidate.draws - model.draws;
                Ok::<_, &'static str>(candidate)
            },
            |model, row| Ok(1. - model.brier(row)),
        )?;
        // Continue the fixed baseline at its original rate and batch size.
        // Equal training draws need not imply equal optimizer steps or time.
        for _ in &choices {
            study.fixed = train(&study.fixed, fixed, &training)?;
        }
        study.screened += screening.len();
        study.pairs += trial.confirmation.pairs;
        study.retired += pairs.get();
        if let Some(candidate) = trial.promoted {
            center = *choices.get(trial.winner).ok_or("unknown action")?;
            study.tuned = candidate;
        }
        println!(
            "stop={:?} pairs={} deployed_draws={} rate={} batch={}",
            trial.confirmation.stop,
            trial.confirmation.pairs,
            study.tuned.draws,
            center.rate,
            center.batch_size
        );
        // A decline concerns this challenger only. An inconclusive block
        // leaves the incumbent in place and permits a fresh attempt.
        if trial.confirmation.stop == Stop::Decline {
            break;
        }
    }
    Ok(study)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = examples(11, TRAIN + SCREEN + 4 * PAIRS + TEST);
    let [train, screen, confirm, test] = partitions(&data).ok_or("short dataset")?;
    let study = compare(train, &screen, &confirm)?;
    println!(
        "tuning_draws={} fixed_draws={} screening_scores={} confirmation_pairs={} retired_rows={}",
        study.draws, study.fixed.draws, study.screened, study.pairs, study.retired
    );
    // Evaluate both frozen predictors on exactly the same untouched rows.
    let mut pairs = PairedSamples::new();
    let result = evaluate(&study, test, |models, row| {
        let tuned = models.tuned.brier(row);
        let fixed = models.fixed.brier(row);
        pairs.observe(tuned, fixed)?;
        Ok::<_, arbolearn::root::Error>(GeneralSum([tuned, fixed]))
    })?;
    let GeneralSum([tuned, fixed]) = result.value;
    println!(
        "test_rows={} tuned_brier={tuned:.6} fixed_brier={fixed:.6}",
        result.visits
    );
    let change = pairs.comparison()?;
    println!(
        "tuned_minus_fixed={:.6} paired_se={:.6} lower={} equal={} higher={}",
        change.mean_delta,
        change
            .standard_error
            .ok_or("too few independent test rows")?,
        change.lower,
        change.equal,
        change.higher,
    );
    Ok(())
}

#[test]
fn splits_are_disjoint_and_rejected_training_counts_toward_the_fixed_budget()
-> Result<(), Box<dyn std::error::Error>> {
    let data = examples(21, TRAIN + SCREEN + PAIRS + TEST);
    let sets = partitions(&data).ok_or("short dataset")?;
    assert_eq!(sets.each_ref().map(Vec::len), [TRAIN, SCREEN, PAIRS, TEST]);
    let ids: std::collections::HashSet<_> = sets
        .iter()
        .flatten()
        .copied()
        .map(std::ptr::from_ref)
        .collect();
    assert_eq!(ids.len(), data.len());
    let [train, screen, confirm, test] = sets;
    let study = compare(train, &screen, &confirm)?;
    assert_eq!(study.draws, study.fixed.draws);
    assert!(study.draws > TRAIN);
    assert!(study.draws > study.tuned.draws);
    assert_eq!(
        (study.screened, study.retired, test.len()),
        (SCREEN, PAIRS, TEST)
    );
    assert!(study.pairs <= study.retired);
    Ok(())
}
