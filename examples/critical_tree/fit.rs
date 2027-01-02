//! Fit from separate solved games. Only use the teacher to label training
//! rows or to grade decisions that are already fixed.

use super::*;
use arbolearn::rl::linear::{Linear, tree};

const C: f64 = std::f64::consts::SQRT_2;
const NOISE: f64 = 0.2;
const PENALTY: f64 = 0.25;

fn train(seeds: std::ops::Range<u64>, visits: u32) -> Result<Linear<7, 1>> {
    let examples = seeds
        .map(|seed| {
            let p = Position::new(seed);
            let tree = search(p, C, NOISE, visits)?;
            let inputs = tree.outcome().tree_evidence(tree::rules())?;
            let best = p.draw().0;
            Ok(inputs
                .into_iter()
                .map(move |(a, x)| (tree::features(x), f64::from(a == best))))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Linear::fit_uniform_policy(examples, PENALTY)?)
}

#[derive(Default)]
struct Grade {
    played: u32,
    fitted: u32,
    posterior: u32,
    gains: u32,
    losses: u32,
    recovered: u32,
    dropped: u32,
    log_loss: f64,
}

impl Grade {
    fn test(
        &mut self,
        model: &Linear<7, 1>,
        visits: u32,
        seed: u64,
        previous: &mut Option<bool>,
    ) -> Result<()> {
        let p = Position::new(seed);
        let search = search(p, C, NOISE, visits)?;
        let out = search.outcome();
        let played = out.played_action().ok_or("missing recommendation")?;
        let row = out.evaluate_tree(tree::selector(model, Rule::Boltzmann(1.)))?;
        let targets = row.targets();
        let choice = *targets.preferred_mode(&played).ok_or("missing choice")?;
        let reference =
            chosen(Rule::Argmax.targets(0, posterior(&out)?)?).ok_or("missing posterior")?;
        let best = p.draw().0;
        let hit = choice == best;
        self.played += u32::from(played == best);
        self.fitted += u32::from(hit);
        self.posterior += u32::from(reference == best);
        self.gains += u32::from(hit && played != best);
        self.losses += u32::from(!hit && played == best);
        self.log_loss -= row.estimate(Some(best))?.probability.ln();
        if let Some(before) = previous.replace(hit) {
            self.recovered += u32::from(hit && !before);
            self.dropped += u32::from(!hit && before);
        }
        Ok(())
    }
}

pub(super) fn run(start: Option<&str>, samples: Option<&str>) -> Result<()> {
    let start = start.unwrap_or("0").parse::<u32>()?;
    let samples = samples.unwrap_or("1000").parse::<u32>()?;
    if samples == 0 {
        return Err("empty test panel".into());
    }
    let end = start
        .checked_add(samples)
        .ok_or("test seed range overflow")?;
    // Split the seed space before fitting, regardless of the panel size.
    let training = (1_u64 << 32) + u64::from(start);
    let train_end = training + u64::from(samples);
    println!("Train {training}..{train_end}, test {start}..{end}, flip {NOISE}, c {C}");
    println!("visits played fitted posterior gains losses recovered dropped cross_entropy");
    let mut previous = vec![None; samples as usize];
    for visits in [10, 50, 100, 500, 1000] {
        let model = train(training..train_end, visits)?;
        let mut grade = Grade::default();
        for (seed, before) in (start..end).zip(&mut previous) {
            grade.test(&model, visits, u64::from(seed), before)?;
        }
        let Grade {
            played,
            fitted,
            posterior,
            gains,
            losses,
            recovered,
            dropped,
            log_loss,
        } = grade;
        if fitted + losses != played + gains || !log_loss.is_finite() {
            return Err("invalid grade".into());
        }
        println!(
            "{visits} {played} {fitted} {posterior} {gains} {losses} {recovered} {dropped} {:.6}",
            log_loss / f64::from(samples)
        );
        println!("weights {:?}", model.weights());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_and_grade_disjoint_roots_and_balance_the_paired_changes() -> Result<()> {
        let start = 1_u64 << 32;
        let fit = train(start..start + 32, 50)?;
        let mut grade = Grade::default();
        for seed in 0..16 {
            grade.test(&fit, 50, seed, &mut Some(false))?;
        }
        assert_eq!(grade.fitted + grade.losses, grade.played + grade.gains);
        assert_eq!((grade.recovered, grade.dropped), (grade.fitted, 0));
        assert!(grade.log_loss.is_finite());
        Ok(())
    }
}
