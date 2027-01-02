//! Intervene on the forecast horizon, the commitment length, or one extra review.
use super::{
    DURATIONS, Episode, MountainCar, Result, Review, Rule, TEST, fit, fitted, paired, rollout,
    total, training,
};
use std::collections::BTreeMap;

pub(crate) fn run() -> Result<()> {
    println!(
        "block,horizon,duration,turn,return,goals,decisions,predictions,reviews,switches,rescued,lost,base_wins,base_losses,base_worst_seed,base_worst_delta,fixed_wins,fixed_losses,fixed_worst_seed,fixed_worst_delta"
    );
    for b in 0..8 {
        let models = fit(&training(b)?)?;
        let full = Rule::Predict(fitted(&models, "full")?, f64::abs);
        let first = 31_000_600 + 1000 * b;
        let mut cells = BTreeMap::new();
        for h in DURATIONS {
            for d in DURATIONS.into_iter().take_while(|&d| d <= h) {
                let runs = (first..first + TEST)
                    .map(|seed| rollout(full, h, d, Review::None, seed))
                    .collect::<Result<Vec<_>>>()?;
                cells.insert((h, d, 0), runs);
            }
        }
        let turns = (first..first + TEST)
            .map(|seed| rollout(full, 8, 8, Review::Turn, seed))
            .collect::<Result<Vec<_>>>()?;
        cells.insert((8, 8, 1), turns);
        let base = cells.get(&(8, 8, 0)).ok_or("missing baseline")?;
        for ((h, d, turn), runs) in &cells {
            let fixed = cells.get(&(8, *d, 0)).ok_or("missing fixed duration")?;
            let score = total(runs);
            let (mut rescued, mut lost) = (0, 0);
            for (r, prior) in runs.iter().zip(base) {
                rescued += usize::from(r.goals > prior.goals);
                lost += usize::from(r.goals < prior.goals);
            }
            println!(
                "{b},{h},{d},{turn},{},{},{},{},{},{},{rescued},{lost},{},{}",
                score.reward,
                score.goals,
                score.decisions,
                score.predictions,
                score.reviews,
                score.switches,
                paired(runs, base, first),
                paired(runs, fixed, first)
            );
        }
    }
    Ok(())
}

fn probes(rule: Rule<'_>, seed: u64) -> Result<Vec<(usize, Episode)>> {
    let mut rows = Vec::new();
    for t in (1..MountainCar::LIMIT).filter(|t| !t.is_multiple_of(8)) {
        let one = rollout(rule, 8, 8, Review::Once(t), seed)?;
        assert_eq!(one.reviews, 1);
        assert_eq!(one.predictions, 24 * (one.steps.div_ceil(8) + 1));
        if one.switches == 0 {
            assert_eq!(one.goals, 0);
        }
        rows.push((t, one));
    }
    Ok(rows)
}

pub(crate) fn timeouts() -> Result<()> {
    println!(
        "seed,h8_d1,h8_d2,h8_d4,h8_d8,h2_d2,turn_return,turn_reviews,turn_switches,first_switch,first_turn,probes,switches,rescues,best_t,best_return"
    );
    for (b, seeds) in [
        (3, [31_003_334, 31_003_345].as_slice()),
        (5, [31_005_357].as_slice()),
    ] {
        let models = fit(&training(b)?)?;
        let full = Rule::Predict(fitted(&models, "full")?, f64::abs);
        for &seed in seeds {
            let fixed = |h, d| rollout(full, h, d, Review::None, seed);
            let base = fixed(8, 8)?;
            assert_eq!(base.goals, 0);
            let turn = rollout(full, 8, 8, Review::Turn, seed)?;
            let rows = probes(full, seed)?;
            let changes = rows.iter().map(|(_, r)| r.switches).sum::<usize>();
            let wins = rows.iter().map(|(_, r)| r.goals).sum::<usize>();
            let (t, best) = rows
                .iter()
                .min_by_key(|(_, r)| r.steps)
                .ok_or("missing probes")?;
            println!(
                "{seed},{},{},{},{},{},{},{},{},{},{},{},{changes},{wins},{t},{}",
                fixed(8, 1)?.reward,
                fixed(8, 2)?.reward,
                fixed(8, 4)?.reward,
                base.reward,
                fixed(2, 2)?.reward,
                turn.reward,
                turn.reviews,
                turn.switches,
                base.first_switch.ok_or("no switch")?,
                base.first_turn.ok_or("no turn")?,
                rows.len(),
                best.reward
            );
        }
    }
    Ok(())
}

#[test]
fn one_extra_decision_can_precede_a_reversal() -> Result<()> {
    let models = fit(&training(3)?)?;
    let full = Rule::Predict(fitted(&models, "full")?, f64::abs);
    let play = |review| rollout(full, 8, 8, review, 31_003_334);
    let original = play(Review::None)?;
    let early = play(Review::Once(31))?;
    let turn = play(Review::Turn)?;
    assert_eq!(
        (original.first_switch, original.first_turn),
        (Some(32), Some(35))
    );
    assert_eq!((original.goals, turn.goals, early.goals), (0, 0, 1));
    assert_eq!((early.steps, early.reviews, early.switches), (180, 1, 1));
    Ok(())
}
