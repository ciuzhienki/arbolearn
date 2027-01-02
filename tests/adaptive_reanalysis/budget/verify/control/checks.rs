//! Small deterministic and algebraic checks independent of the fit panels.

use super::super::{rollout, screen};
use super::*;
use arbolearn::{rl::mdp::Branch, rng::Rng};

fn chain(discount: f64, payment: f64) -> Result<(Mdp, Policy, Policy)> {
    let mut continuation = Branch::new(1., 1, 0.);
    continuation.discount = discount;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 2, 0.)], vec![continuation]],
            vec![vec![Branch::new(1., 2, payment)], vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let old = vec![Some(0), Some(0), None];
    let new = vec![Some(1), Some(0), None];
    Ok((model, old, new))
}

#[test]
fn an_exact_critic_removes_coin_noise_and_a_reversed_one_quadruples_variance() -> Result<()> {
    let (world, _, policy) = chain(0.5, 4.)?;
    let expected = 2. * GAMMA;
    let mut survived = 0;
    for seed in 0..128 {
        let keep = Rng::new(seed).fork().open01() < GAMMA;
        survived += usize::from(keep);
        for value in [4., -4.] {
            let mut cost = Ledger::default();
            let (raw, steps, credit) = rollout(&world, &policy, seed, false, |draw| {
                cost.correction(draw, &[0., value])
            })?;
            assert_eq!(raw, 2. * f64::from(keep));
            assert_eq!(steps, 1 + usize::from(keep));
            assert_eq!((cost.draws, cost.lookups), (1, 1));
            let error = raw + credit - expected;
            let predicted = if value > 0. {
                0.
            } else {
                2. * (raw - expected)
            };
            assert!((error - predicted).abs() < 1e-12);
        }
    }
    assert!(survived > 0 && survived < 128);
    Ok(())
}

#[test]
fn zero_discount_and_the_last_step_need_no_value_lookup() -> Result<()> {
    let (world, old, new) = chain(0., 1.)?;
    let (raw, adjusted, mut cost) = validate(&world, [&old, &new], false, 3, &[])?;
    assert_eq!(cost.steps, [2 * PAIRS as usize; 2]);
    assert_eq!(cost.draws, 0);
    assert!(!raw.switch && !adjusted.switch);
    for keep in [false, true] {
        let last = Draw {
            step: STEPS,
            next: 1,
            weight: 1.,
            keep,
        };
        assert_eq!(cost.correction(last, &[])?, 0.);
    }
    assert_eq!((cost.draws, cost.lookups), (2, 0));
    Ok(())
}

#[test]
fn the_original_and_corrected_readings_share_exactly_one_pair_stream() -> Result<()> {
    let (world, old, new) = chain(0.5, 0.75)?;
    for policies in [[&old, &old], [&old, &new]] {
        let (raw, adjusted, cost) = validate(&world, policies, true, 57, &[0., 0.75])?;
        let original = screen(true, 57, [&world, &world], policies)?;
        let [_, real] = original.blocks;
        let [_, _, _, _, pooled, _] = original.choices;
        assert_eq!(raw.blocks, real.map(|b| b.gain));
        assert_eq!(raw.switch, pooled.accept);
        assert_eq!(cost.steps, real.map(|b| b.steps));
        assert_eq!(cost.steps.iter().sum::<usize>(), pooled.real_steps);
        let [a, b] = policies;
        if a == b {
            assert_eq!(cost.steps, [0; 2]);
            assert_eq!((cost.draws, cost.lookups), (0, 0));
            assert!(!adjusted.switch);
        } else {
            assert_eq!(cost.draws, 2 * PAIRS as usize);
            assert_eq!(cost.lookups, cost.draws);
        }
    }
    Ok(())
}

#[test]
fn a_strict_tie_can_miss_a_gain_and_a_positive_estimate_can_accept_a_loss() -> Result<()> {
    let tie = Estimate::pooled([1., -1.])?;
    let yes = Estimate::pooled([1., 0.])?;
    assert!(!tie.switch && yes.switch);
    let miss = Score::reveal(tie, 2.);
    assert_eq!((miss.loss, miss.missed, miss.regret()), (0., 2., 2.));
    assert_eq!(miss.squared_error, 4.);
    let harm = Score::reveal(yes, -1.);
    assert_eq!((harm.loss, harm.missed, harm.regret()), (1., 0., 1.));
    assert_eq!(harm.squared_error, 2.25);
    Ok(())
}
