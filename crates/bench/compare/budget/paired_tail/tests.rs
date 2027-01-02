use super::*;
use std::cell::Cell;

fn live(s: usize, reward: f64) -> Transition {
    Transition {
        next: Some(s + 1),
        edge: Backup {
            reward,
            discount: GAMMA,
        },
    }
}

#[test]
fn all_four_step_binary_paths_and_every_partial_spending_limit() -> Result<()> {
    let bounds = Bounds::new((0., 1.), 4);
    let policies: [Policy<'_>; 2] = [&[Some(0); 4], &[Some(1); 4]];
    let mut reversals = 0;
    for mask in 0u32..256 {
        let simulate =
            |s: usize, a: usize, _: Draw| Ok(live(s, f64::from(mask & (1u32 << (2 * s + a)) != 0)));
        let trial = Trial {
            policies,
            bounds: &bounds,
            simulate: &simulate,
        };
        for limit in 0..=8 {
            let mut pairs = [Pair::new(0, 0)];
            let stop = funded(&trial, &mut pairs, limit)?;
            let [p] = &mut pairs;
            assert_eq!(stop.work.calls, p.calls);
            assert!(p.calls <= limit && p.calls.is_multiple_of(2));
            while !p.done() {
                assert!(p.step(&trial, 2)?);
            }
            assert_eq!(p.calls, 8);
            let full = p.score();
            assert!(stop.low <= full && full <= stop.high);
            if stop.point > 0. && full <= 0. {
                reversals += 1;
                assert!(stop.low <= 0.);
            }
        }
    }
    assert!(reversals > 0);
    Ok(())
}

#[test]
fn no_draw_for_half_a_fork_and_no_bootstrap_after_the_last_edge() -> Result<()> {
    let calls = Cell::new(0);
    let simulate = |s, a, _: Draw| {
        calls.set(calls.get() + 1);
        Ok(live(s, f64::from(a == 1)))
    };
    let trial = Trial {
        policies: [&[Some(0), Some(0)], &[Some(0), Some(1)]],
        bounds: &Bounds::new((0., 1.), 2),
        simulate: &simulate,
    };
    let mut pairs = [Pair::new(0, 0)];
    let stop = funded(&trial, &mut pairs, 2)?;
    assert_eq!((calls.get(), stop.work.shared, stop.work.calls), (1, 1, 1));
    assert!(stop.low <= 0. && stop.high > 0.);
    let [p] = &mut pairs;
    assert!(p.step(&trial, 2)?);
    assert!(p.done());
    assert_eq!(p.score(), GAMMA);
    assert_eq!(p.calls, 3);
    Ok(())
}

#[test]
fn settled_prefix_matches_remaining_tail_with_terminal_and_live_sides() -> Result<()> {
    let simulate = |s, a, _: Draw| {
        let mut step = live(s, 1.);
        if a == 0 {
            step.edge.discount = 0.;
        }
        Ok(step)
    };
    let trial = Trial {
        policies: [&[Some(0); 4], &[Some(1); 4]],
        bounds: &Bounds::new((0., 1.), 4),
        simulate: &simulate,
    };
    let mut pairs = [Pair::new(0, 0)];
    let stop = funded(&trial, &mut pairs, 8)?;
    assert!(stop.low > 0.);
    assert_eq!(stop.work.calls, 3);
    let [p] = &mut pairs;
    while !p.done() {
        assert!(p.step(&trial, 1)?);
    }
    assert_eq!(p.calls, 5);
    assert!(stop.low <= p.score() && p.score() <= stop.high);
    Ok(())
}

#[test]
fn invalid_reward_and_missing_positive_continuation_do_not_advance_the_side() {
    let bounds = Bounds::new((-1., 1.), 2);
    let mut side = Side {
        state: Some(0),
        edges: Vec::new(),
    };
    let mut cut = live(0, 0.);
    cut.next = None;
    assert!(side.push(cut, &bounds).is_err());
    assert!(side.push(live(0, 1.1), &bounds).is_err());
    assert!(side.edges.is_empty());
}
