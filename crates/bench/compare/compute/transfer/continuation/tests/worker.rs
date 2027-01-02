use super::*;
use std::cell::Cell;

#[test]
fn visits_match_original_sessions() {
    let model = Estimate {
        coin: 0.44,
        cue: 0.75,
    };
    for i in 0..170 {
        let h = history(i);
        assert_eq!(h.index(), i);
        let k = 19_400_000 + i as u64;
        let mut used = 0;
        let moments = game::moments(h, model, k, &mut used);
        for (level, m) in moments.into_iter().enumerate() {
            let n = if i < 2 { 64 } else { 8 << level };
            let steps = Cell::new(0);
            assert_eq!(game::search(h, model, k, &[n], &steps), [u32::from(m.yes)]);
            if level == 1 {
                assert_eq!(used, steps.get());
            }
        }
    }
}

#[test]
fn single_arm_and_ties() {
    assert_eq!(
        Moments {
            yes: 0,
            total: [-2, 0]
        }
        .best(8),
        0
    );
    assert_eq!(
        Moments {
            yes: 8,
            total: [0, -2]
        }
        .best(8),
        1
    );
    assert_eq!(
        Moments {
            yes: 6,
            total: [2, 6]
        }
        .best(8),
        0
    );
    assert_eq!(
        Moments {
            yes: 6,
            total: [2, 7]
        }
        .best(8),
        1
    );
}

#[test]
fn recover_completed_guesses_and_cue_accuracy() {
    let mut counts = Counts::default();
    counts.update([0, 31, 1, 30, 0, 31, 1, 30]);
    assert_eq!((counts.n, counts.ones, counts.correct), (8, 4, 24));
    counts.update([16; 8]);
    assert_eq!((counts.n, counts.ones, counts.correct), (16, 4, 24));
}

#[test]
fn final_decisions_and_costs() {
    let fit = train(
        Counts::default(),
        &mut Rng::new(1),
        &mut Rng::new(2),
        &mut Rng::new(3),
    );
    for table in fit.trials {
        for (k, d) in table.into_iter().enumerate().skip(42) {
            let h = history(k);
            assert_eq!([d.aligned, d.random, d.wide, d.fixed], [d.immediate; 4]);
            assert_eq!(u8::from(d.immediate > 0), h.guess(0));
        }
    }
    assert_eq!(fit.transitions, [5120, 5120, 3008, 5120, 5120, 2304]);
}
