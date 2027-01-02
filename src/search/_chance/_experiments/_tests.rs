use super::*;
use crate::_testing::dice::RISKY;

#[test]
fn a_fully_enumerated_roll_has_the_exact_expectation() {
    // The second player trails by three. Outcomes pay the first player 1, 0, -1.
    let roll = Dice {
        scores: [3, 0],
        plies: 2,
        rolling: Some(RISKY),
        ..Dice::new(1)
    };
    assert!((roll.expectimax() - 0.3).abs() < 1e-12);
    for rule in [
        ChanceRule::Library,
        ChanceRule::Tied,
        ChanceRule::Phased,
        ChanceRule::Inclusion,
        ChanceRule::Ordered,
        ChanceRule::Sampled,
    ] {
        let error = run(&roll, 64, rule, false, &mut Noisy::default(), SEED);
        assert!(error.abs() < 1e-12, "{rule:?}: {error}");
    }
}

#[test]
fn constant_payoffs_isolate_the_afterstate_weight() {
    let roll = Dice {
        scores: [0, 1],
        plies: 2,
        rolling: Some(RISKY),
        ..Dice::new(1)
    };
    let bias = 0.5;
    let shift = state_noise(&roll, 0.3) + bias;
    for rule in [
        ChanceRule::Library,
        ChanceRule::SampledMean,
        ChanceRule::Inclusion,
        ChanceRule::Ordered,
    ] {
        for afterstates in [false, true] {
            let error = run(&roll, 8, rule, afterstates, &mut Noisy::new(bias), SEED);
            let expected = if afterstates { shift / 9.0 } else { 0.0 };
            assert!(
                (error - expected).abs() < 1e-12,
                "{rule:?} {afterstates}: {error}"
            );
        }
    }
    // Terminal children have no improvement to add to the control variate.
    let error = run(
        &roll,
        8,
        ChanceRule::ControlVariate,
        true,
        &mut Noisy::new(bias),
        SEED,
    );
    assert!((error - shift).abs() < 1e-12);
}

#[test]
fn parallel_errors_preserve_the_draw_order_and_seeds() {
    let rolls = chance_states(&Dice::new(2), 9, 12, SEED);
    let errors = measure(&rolls, 8, ChanceRule::Sampled, false, Noisy::default);
    let mut evaluator = Noisy::default();
    let reference: Vec<_> = rolls
        .iter()
        .enumerate()
        .map(|(i, d)| {
            assert!(d.rolling.is_some() && d.outcome().is_none());
            run(d, 8, ChanceRule::Sampled, false, &mut evaluator, i as u64)
        })
        .collect();
    assert_eq!(errors, reference);
    assert_eq!(paired_sign_test(&errors, &reference), (0, 0, 1.0));
    assert_eq!(
        paired_sign_test(&[-1.0, 0.0, 1.0], &[0.0, -1.0, -1.0]),
        (1, 1, 1.0)
    );
    assert_eq!(mean_square(&[-1.0, 0.0, 1.0]), 2.0 / 3.0);
}
