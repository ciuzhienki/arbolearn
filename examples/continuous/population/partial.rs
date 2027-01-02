//! Hold fixed the common population, the first 192 outcomes, and every
//! elimination. Evaluate each recommendation on the very same finalists.

use super::*;
use arbolearn::sampled::Outcome;

const LAST: [u32; 6] = [1, 3, 6, 9, 11, 12];

#[derive(Default)]
struct Scores {
    full: Vec<f64>,
    raw: Vec<f64>,
    adjusted: Vec<f64>,
}

impl Scores {
    fn report(&self, extra: u32, name: &str) {
        let (raw, raw_se, _) = paired(&self.raw, &self.full);
        let (corrected, adjusted_se, _) = paired(&self.adjusted, &self.full);
        let (gain, se, increased) = paired(&self.adjusted, &self.raw);
        let decreased = self
            .adjusted
            .iter()
            .zip(&self.raw)
            .filter(|(a, b)| a < b)
            .count();
        println!(
            "extra={extra} selection={name} raw={raw:+.4} raw_se={raw_se:.4} adjusted={corrected:+.4} adjusted_se={adjusted_se:.4} gain={gain:+.4} se={se:.4} increased={increased} decreased={decreased}"
        );
    }
}

#[derive(Default)]
struct Recommendations {
    last: Vec<f64>,
    visits: Vec<f64>,
    mean: Vec<f64>,
    paired: Vec<f64>,
}

impl Recommendations {
    fn record(
        &mut self,
        raw: &Outcome<[f64; 5]>,
        adjusted: &Outcome<[f64; 5]>,
        held: &[f64],
    ) -> Result<()> {
        // Old sampled behavior chose the last tie, even if every
        // controller had exactly the same number of episodes.
        let old = raw
            .policy
            .iter()
            .enumerate()
            .max_by_key(|(_, m)| m.visits)
            .map(|(i, _)| i);
        let score = |slot: Option<usize>| {
            slot.and_then(|i| held.get(i))
                .copied()
                .ok_or("missing finalist")
        };
        self.last.push(score(old)?);
        self.visits.push(score(raw.best_slot())?);
        self.mean.push(score(raw.best_mean_slot())?);
        self.paired.push(score(adjusted.best_mean_slot())?);
        Ok(())
    }

    fn report(&self, extra: u32) {
        let legacy = self.last.iter().sum::<f64>() / self.last.len() as f64;
        for (name, results) in [
            ("visits", &self.visits),
            ("mean", &self.mean),
            ("paired", &self.paired),
        ] {
            let (gain, se, increased) = paired(results, &self.last);
            let decreased = results
                .iter()
                .zip(&self.last)
                .filter(|(a, b)| a < b)
                .count();
            println!(
                "extra={extra} recommended={name} legacy={legacy:.4} gain={gain:+.4} se={se:.4} increased={increased} decreased={decreased}"
            );
        }
    }
}

fn estimates(outcome: &Outcome<[f64; 5]>) -> Vec<f64> {
    outcome.policy.iter().map(|m| m.mean).collect()
}

// Ignore a common offset. This is half the mean squared error of a
// contrast between two independently drawn finalist slots.
fn contrast_error(prediction: &[f64], held: &[f64]) -> f64 {
    let n = held.len() as f64;
    let errors = prediction.iter().zip(held).map(|(x, y)| x - y);
    let bias = errors.clone().sum::<f64>() / n;
    errors.map(|x| (x - bias).powi(2)).sum::<f64>() / n
}

pub(in super::super) fn compare(first: u64, fits: u64) -> Result<()> {
    let mut reports = LAST.map(|extra| {
        (
            extra,
            Scores::default(),
            Recommendations::default(),
            [Rule::GREEDY, ELITES].map(|rule| (rule, Scores::default())),
        )
    });
    for seed in first..first.checked_add(fits).ok_or("fit seeds overflow")? {
        let mut rng = Rng::new(seed);
        let probe = rng.next_u64();
        let tree = rng.next_u64();
        let optimizer = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
        // Simulate only the longest run. Verify the whole prefix of
        // candidates and simulator draws before comparing any pair.
        let mut history = Vec::new();
        let max = LAST.iter().copied().max().ok_or("missing budget")?;
        generation_at(&optimizer, SharedHalving, tree, max, |w, s| {
            let y = score(w, s, 1)?.mean_reward();
            history.push((*w, s, y));
            Ok(y)
        })?;
        let run = |k| {
            let mut stream = history.iter();
            generation_at(&optimizer, SharedHalving, tree, k, |w, s| {
                let &(candidate, seed, y) = stream.next().ok_or("short run")?;
                if (candidate, seed) != (*w, s) {
                    return Err("a different candidate or scenario changed the comparison".into());
                }
                Ok(y)
            })
        };
        let reference = run(0)?;
        let base = reference.retained();
        let initial = estimates(&base);
        let held = base
            .policy
            .iter()
            .map(|m| Ok(score(&m.action, probe, HOLDOUT)?.mean_reward()))
            .collect::<Result<Vec<_>>>()?;
        for (extra, errors, choices, methods) in &mut reports {
            let results = run(*extra)?;
            let raw = results.retained();
            let adjusted = results.paired_estimates()?;
            if results.slots() != reference.slots()
                || !raw
                    .policy
                    .iter()
                    .map(|m| m.action)
                    .eq(base.policy.iter().map(|m| m.action))
            {
                return Err("the extra visits changed the finalist set".into());
            }
            // Unchanged slots keep their original returns. Each newly
            // visited slot receives exactly one additional sample.
            let mut changed = 0;
            for (before, after) in base.policy.iter().zip(&raw.policy) {
                match after.visits.checked_sub(before.visits) {
                    Some(0) if after.mean == before.mean => (),
                    Some(1) => changed += 1,
                    _ => return Err("different prefixes or counts".into()),
                }
            }
            if changed != *extra {
                return Err("wrong number of additional visits".into());
            }
            choices.record(&raw, &adjusted, &held)?;
            let measured = estimates(&raw);
            let paired = estimates(&adjusted);
            errors.full.push(contrast_error(&initial, &held));
            errors.raw.push(contrast_error(&measured, &held));
            errors.adjusted.push(contrast_error(&paired, &held));
            for (rule, out) in methods {
                out.full.push(rule.expected_with(&initial, &held)?);
                out.raw.push(rule.expected_with(&measured, &held)?);
                out.adjusted.push(rule.expected_with(&paired, &held)?);
            }
        }
    }
    println!(
        "first={first} fits={fits} holdout={HOLDOUT} episodes={}",
        POPULATION.population * REPEATS as usize
    );
    for (extra, errors, choices, methods) in reports {
        choices.report(extra);
        errors.report(extra, "contrast_mse");
        for (rule, out) in methods {
            out.report(
                extra,
                if rule == Rule::GREEDY {
                    "best"
                } else {
                    "elite"
                },
            );
        }
    }
    Ok(())
}

#[test]
fn the_first_partial_round_is_the_only_difference() {
    compare(13700, 2).unwrap();
    assert!(compare(u64::MAX, 2).is_err());
}
