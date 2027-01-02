//! Keep the search stream fixed while integrating hidden outcomes. The paired histories here are evaluated without refitting policies.

use super::{BUDGET, Result, SEEDS, Trial, estimate, games::Strategies, tasks::delayed_with_reset};
use arbolearn::rng::Rng;
use arbolearn::root::PairedSamples;
use arbolearn::sampled::Outcome;

fn cue_score(trial: Trial, remember: bool) -> Result<f64> {
    let mut total = 0.;
    for bit in [false, true] {
        // Select a reset for each equiprobable initial signal. Neither affects the independently seeded policy or its private samples.
        let mut reset = Rng::new(0);
        while (reset.clone().open01() < 0.5) != bit {
            reset.next_u64();
        }
        total += 0.5 * delayed_with_reset(trial, remember, reset)?.score;
    }
    Ok(total)
}

fn probability(policy: &Outcome<bool>, action: bool) -> f64 {
    policy
        .policy
        .iter()
        .filter(|p| p.action == action)
        .map(|p| p.probability)
        .sum()
}

impl Strategies {
    fn public_bound(&self) -> f64 {
        let positive = [false, true]
            .into_iter()
            .zip(&self.private)
            .map(|(bit, report)| {
                let prior = if bit == self.majority { 0.8 } else { 0.2 };
                prior * probability(report, true)
            })
            .sum::<f64>();
        positive.max(1. - positive)
    }

    // For every fixed guess, reporting one's true bit strictly dominates lying. Against that response, the public optimum is the prior mode.
    fn honest_match(&self) -> f64 {
        0.2 + 0.6 * probability(&self.public, self.majority)
    }
}

type Pair = (&'static str, f64, f64);

fn compare(seed: u64) -> Result<Vec<Pair>> {
    let one = Trial { seed, budget: 1 };
    let many = Trial {
        seed,
        budget: BUDGET,
    };
    let majority = seed.is_multiple_of(2);
    let a = Strategies::fit(one, majority)?;
    let b = Strategies::fit(many, majority)?;
    let aa = a.score(&a, 0)?;
    let bb = b.score(&b, 0)?;
    let ab = a.score(&b, 0)?;
    let ba = b.score(&a, 0)?;
    let actor = ((ba - aa) + (bb - ab)) * 0.5;
    let opponent = ((ab - aa) + (bb - ba)) * 0.5;
    assert!((actor + opponent - (bb - aa)).abs() < 1e-12);
    let mirrored = |trial, policy: &Strategies| -> Result<f64> {
        let other = Strategies::fit(trial, !majority)?;
        Ok(0.5 * (policy.honest_match() + other.honest_match()))
    };
    let report_a = a.score(&a, 1)?;
    let report_b = b.score(&b, 1)?;
    let private_bound = |p: &Strategies| 0.5 * (1. + p.honest_match());
    assert!(report_a <= private_bound(&a) + 1e-12 && report_b <= private_bound(&b) + 1e-12);
    assert!(aa <= a.public_bound() + 1e-12 && bb <= b.public_bound() + 1e-12);
    let blind = (cue_score(one, false)?, cue_score(many, false)?);
    let memory = (cue_score(one, true)?, cue_score(many, true)?);
    assert_eq!(blind, (0.5, 0.5));
    assert_eq!(memory, (0.5, 1.));
    let balanced = mirrored(one, &a)?;
    assert_eq!(balanced, 0.5);
    Ok(vec![
        ("cue_blind", blind.0, blind.1),
        ("cue_memory", memory.0, memory.1),
        ("public_joint", aa, bb),
        ("public_bound", a.public_bound(), b.public_bound()),
        ("public_first_opponent", aa, ba),
        ("public_full_opponent", ab, bb),
        ("public_honest", a.honest_match(), b.honest_match()),
        ("public_honest_balanced", balanced, mirrored(many, &b)?),
        ("private_joint", report_a, report_b),
        ("private_bound", private_bound(&a), private_bound(&b)),
        ("public_actor_effect", 0., actor),
        ("public_opponent_effect", 0., opponent),
    ])
}

pub(super) fn run(first: u64, csv: bool) -> Result<()> {
    let mut rows = Vec::new();
    for seed in first..first + SEEDS {
        let values = compare(seed)?;
        if csv {
            if rows.is_empty() {
                println!("seed,metric,first,full");
            }
            for (name, a, b) in &values {
                println!("{seed},{name},{a},{b}");
            }
        }
        rows.push(values);
    }
    if !csv {
        for (index, (name, _, _)) in rows.first().ok_or("empty panel")?.iter().enumerate() {
            let mut first = 0.;
            let mut changes = PairedSamples::new();
            for row in &rows {
                let (key, a, b) = row.get(index).ok_or("missing counterfactual")?;
                assert_eq!(name, key);
                first += *a;
                changes.observe(*b, *a)?;
            }
            let (delta, se) = estimate(changes.comparison()?)?;
            let low = first / SEEDS as f64;
            println!(
                "{name:<24} {low:.6} -> {:.6}, delta {delta:.6}, se {se:.6}",
                low + delta
            );
        }
    }
    Ok(())
}

#[test]
fn identical_public_histories_obey_their_information_bounds() -> Result<()> {
    for (first, ..) in super::replay::PANELS {
        for seed in first..first + SEEDS {
            compare(seed)?;
        }
    }
    Ok(())
}
