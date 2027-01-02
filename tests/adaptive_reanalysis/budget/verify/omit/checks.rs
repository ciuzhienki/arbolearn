//! Controlled signs, cancellations, and repeated visits to a reset state.

use super::*;
use arbolearn::rl::mdp::Branch;

fn synthetic(values: [[f64; 2]; 2]) -> Result<(bool, bool, bool, Tie)> {
    let mut omit = Omit::default();
    for (i, block) in values.into_iter().enumerate() {
        for value in block {
            omit.observe(i, value)?;
        }
    }
    let means = values.map(|[x, y]| (x + y) / 2.);
    let [a, b] = means;
    let raw = a + b > 0.;
    let both = a > 0. && b > 0.;
    let (keep, _) = omit.select(raw)?;
    Ok((raw, both, keep, Tie::classify(means, omit.signs, 1)))
}

#[test]
fn deleting_one_pair_and_requiring_two_positive_blocks_can_disagree_either_way() -> Result<()> {
    assert_eq!(
        synthetic([[10., -9.], [1., 0.]])?,
        (true, true, false, Tie::None)
    );
    assert_eq!(
        synthetic([[0., 0.], [1., 1.]])?,
        (true, false, true, Tie::None)
    );
    // One rare win can be real. The rule necessarily misses it.
    assert_eq!(
        synthetic([[0., 0.], [100., 0.]])?,
        (true, false, false, Tie::None)
    );
    Ok(())
}

#[test]
fn pooled_ties_distinguish_cancellation_within_and_across_blocks() -> Result<()> {
    for (values, tie) in [
        ([[1., -1.], [0., 0.]], Tie::Within),
        ([[1., -1.], [-2., 2.]], Tie::Within),
        ([[1., 1.], [-2., 0.]], Tie::Across),
        ([[0., 0.], [0., 0.]], Tie::EqualReturns),
    ] {
        assert_eq!(synthetic(values)?, (false, false, false, tie));
    }
    Ok(())
}

#[test]
fn a_tied_maximum_is_omitted_once_without_losing_small_residuals() -> Result<()> {
    let mut empty = Omit::default();
    assert!(!empty.select(true)?.0);
    assert!(empty.observe(0, f64::INFINITY).is_err());
    empty.observe(0, 1.)?;
    assert!(!empty.select(true)?.0);
    for small in [-1., 0., 1.] {
        let mut values = [1e280, 1e280, small, -1e280];
        for _ in 0..values.len() {
            let mut omit = Omit::default();
            for x in values {
                omit.observe(0, x)?;
            }
            assert_eq!(omit.select(true)?, (small > 0., Some(small / 3.)));
            assert!(!omit.select(false)?.0);
            values.rotate_left(1);
        }
    }
    Ok(())
}

#[test]
fn returning_to_the_start_never_adds_an_independent_pair() -> Result<()> {
    let world = Mdp::new(
        0,
        (0..2)
            .map(|s| vec![vec![Branch::new(1., s, 0.)]; 2])
            .collect(),
    )?;
    let first = vec![Some(0), Some(0)];
    let unchanged = verify(&world, [&first, &first], 42, false)?;
    assert_eq!(unchanged.tie, Tie::Skipped);
    assert_eq!(unchanged.visits.draws, 0);
    assert_eq!(unchanged.remaining, None);
    for (other, expected) in [
        (vec![Some(0), Some(1)], Tie::Unreached),
        (vec![Some(1), Some(0)], Tie::EqualReturns),
    ] {
        let row = verify(&world, [&first, &other], 42, false)?;
        assert_eq!(row.tie, expected);
        let [left, right] = row.blocks;
        let steps = left.steps + right.steps;
        assert!(row.visits.revisits > 0);
        assert_eq!(row.visits.revisits + 4 * PAIRS as usize, steps);
        assert_eq!(row.visits.draws, steps);
        assert_eq!(row.visits.different > 0, expected == Tie::EqualReturns);
        assert!(row.signs.iter().all(|s| s.zero == PAIRS as usize));
        assert_eq!(row.saved_steps, right.steps);
        assert_eq!(row.remaining, Some(0.));
        assert!(!row.raw && !row.both && !row.omit);
    }
    Ok(())
}

pub(super) fn historical(task: Task, fit: &Fit) {
    let c = &fit.choice;
    match (task, fit.seed) {
        (Task::Cliff, 550_077) => {
            assert!(c.raw && c.both);
            assert!(fit.delta() < 0.);
        }
        (Task::Cliff, 8_370_008) => {
            assert_eq!(c.blocks.map(|b| b.gain), [0., 1.5625]);
            assert!(c.raw && !c.both && fit.delta() > 0.);
        }
        (Task::Cliff, 8_911_205) | (Task::Lake, 8_910_096) => {
            let [a, b] = c.blocks;
            assert_eq!(a.gain + b.gain, 0.);
            assert!(!c.omit && fit.delta() < 0.);
        }
        _ => {}
    }
}
