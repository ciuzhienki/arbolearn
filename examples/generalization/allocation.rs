//! Fixed-cost information and visit controls for the private-bit game.

use super::*;
use arbolearn::sampled::Outcome;

fn count(policy: &Outcome<bool>, budget: u32) -> u32 {
    assert_eq!(policy.policy.iter().map(|m| m.visits).sum::<u32>(), budget);
    let mut yes = 0;
    for m in &policy.policy {
        assert!((m.probability - f64::from(m.visits) / f64::from(budget)).abs() < 1e-12);
        if m.action {
            yes += m.visits;
        }
    }
    yes
}

#[test]
fn reallocating_private_visits_leaves_the_public_search_unchanged() -> Result<()> {
    for seed in 0..16 {
        let trial = Trial { seed, budget: 32 };
        for majority in [false, true] {
            let baseline = Strategies::fit(trial, majority)?;
            let split = Strategies::allocated(trial, majority, [16, 48], 0.8)?;
            let blind = Strategies::allocated(trial, majority, [32, 32], 0.5)?;
            assert_eq!(baseline.public, split.public);
            assert_eq!(baseline.private, blind.private);
        }
    }
    Ok(())
}

#[test]
#[ignore = "replay both 96-call panels and the uniform-belief control"]
fn collect() -> Result<()> {
    println!();
    for first in [2_677_001, 2_787_001] {
        for seed in first..first + 256 {
            for majority in [false, true] {
                for [budget, common, rare] in
                    [[32, 32, 32], [64, 16, 16], [16, 40, 40], [32, 48, 16]]
                {
                    let [n, p] = if majority {
                        [rare, common]
                    } else {
                        [common, rare]
                    };
                    assert_eq!(budget + n + p, 96);
                    let trial = Trial { seed, budget };
                    for belief in [8, 5] {
                        let pair = Strategies::allocated(
                            trial,
                            majority,
                            [n, p],
                            f64::from(belief) / 10.,
                        )?;
                        let [negative, positive] = &pair.private;
                        println!(
                            "signal,{seed},{},{budget},{n},{p},{belief},{},{},{},{},{}",
                            u8::from(majority),
                            count(&pair.public, budget),
                            count(negative, n),
                            count(positive, p),
                            pair.score(&pair, 0)?,
                            pair.score(&pair, 1)?
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
