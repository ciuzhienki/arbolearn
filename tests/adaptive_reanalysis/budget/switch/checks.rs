//! Synthetic witnesses. No panel seed participates in these checks.

use super::*;
use arbolearn::rl::mdp::Branch;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} differs from {b}");
}

fn crossing(second: f64) -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 0.)], vec![Branch::new(1., 2, 0.5)]],
            vec![
                vec![Branch::new(1., 2, 1.)],
                vec![Branch::new(1., 2, second)],
            ],
            vec![vec![], vec![]],
        ],
    )?)
}

#[test]
fn combining_the_short_opening_and_long_continuation_beats_both() -> Result<()> {
    let old = vec![Some(0), Some(0), None];
    let new = vec![Some(1), Some(1), None];
    let pair = [&old, &new];
    let model = crossing(4.)?;
    let (d, gain, truth) = prepare(&model, pair, 2)?;
    assert!(!d.long);
    assert_eq!(d.reset, [0.9, 0.5]);
    close(gain, 3.6);
    let audit = trace(&model, pair, &d, &truth)?;
    close(audit.gain, 2.7);
    close(audit.loss(), 0.);
    close(audit.lookups, 2.);
    close(audit.different, 1.);
    assert_eq!(d.work.comparisons, 4);
    assert_eq!(d.work.values, 18);
    assert_eq!(d.work.flags, 6);
    assert_eq!(d.work.rows, 8);
    assert_eq!(d.work.terms, 8);
    Ok(())
}

#[test]
fn mispricing_the_successor_can_make_the_switch_worse_than_either_policy() -> Result<()> {
    let old = vec![Some(0), Some(0), None];
    let new = vec![Some(1), Some(1), None];
    let pair = [&old, &new];
    let (d, _, _) = prepare(&crossing(4.)?, pair, 2)?;
    let actual = crossing(-1.)?;
    let truth = Tables::new(&actual, pair, 2)?;
    let audit = trace(&actual, pair, &d, &truth)?;
    close(d.score(&actual, pair, None)?, -0.9);
    close(audit.initial + audit.revisit + audit.gain, 0.);
    close(audit.later, 1.8);
    assert_eq!(audit.worst.map(|(_, s, h)| (s, h)), Some((1, 1)));
    Ok(())
}

fn repeated(exit: f64) -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, exit)], vec![Branch::new(1., 0, 1.)]],
            vec![vec![], vec![]],
        ],
    )?)
}

#[test]
fn a_revisit_consumes_one_step_and_ties_keep_the_higher_numbered_short_action() -> Result<()> {
    let old = vec![Some(1), None];
    let new = vec![Some(0), None];
    let pair = [&old, &new];
    let (tie, _, _) = prepare(&repeated(1.)?, pair, 1)?;
    assert!(!tie.long);
    assert_eq!(tie.layers, [vec![0, 0]]);
    let (d, value, _) = prepare(&repeated(1.5)?, pair, 2)?;
    assert!(!d.long);
    assert_eq!(d.layers, [vec![1, 0], vec![0, 0]]);
    close(value, 1. + GAMMA * 1.5);
    let actual = repeated(0.5)?;
    let truth = Tables::new(&actual, pair, 2)?;
    let audit = trace(&actual, pair, &d, &truth)?;
    close(audit.initial + audit.later + audit.gain, 0.);
    close(audit.revisit, GAMMA * 0.5);
    close(audit.lookups, 2.);
    close(audit.different, 1.);
    Ok(())
}

#[test]
fn the_discount_prices_returns_but_never_fractionally_executes_a_lookup() -> Result<()> {
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![
                    Branch {
                        discount: 0.25,
                        ..Branch::new(0.5, 1, 0.)
                    },
                    Branch::new(0.5, 2, 0.),
                ],
                vec![Branch::new(1., 2, 0.1)],
            ],
            vec![vec![Branch::new(1., 2, 1.)], vec![Branch::new(1., 2, 4.)]],
            vec![vec![], vec![]],
        ],
    )?;
    let old = vec![Some(0), Some(0), None];
    let new = vec![Some(1), Some(1), None];
    let pair = [&old, &new];
    let (d, value, truth) = prepare(&model, pair, 8)?;
    assert!(!d.long);
    close(value, 0.5 * 0.25 * GAMMA * 4.);
    let audit = trace(&model, pair, &d, &truth)?;
    close(audit.gain, 0.5 * 0.25 * GAMMA * 3.);
    close(audit.lookups, 1.5);
    close(audit.different, 0.5);
    assert_eq!(d.work.sweeps, [3, 2]);
    assert_eq!((d.work.rows, d.work.terms), (10, 13));
    Ok(())
}

#[test]
fn an_irreversible_choice_can_only_lose_at_reset() -> Result<()> {
    let model = |payment| {
        Mdp::new(
            0,
            vec![
                vec![vec![Branch::new(1., 1, 0.)], vec![Branch::new(1., 2, 0.)]],
                vec![vec![Branch::new(1., 1, 1.)], vec![]],
                vec![vec![Branch::new(1., 2, payment)], vec![]],
            ],
        )
    };
    let old = vec![Some(0), Some(0), Some(0)];
    let new = vec![Some(1), Some(0), Some(0)];
    let pair = [&old, &new];
    let (d, _, _) = prepare(&model(2.)?, pair, 3)?;
    assert!(d.long);
    let truth = model(0.)?;
    let (oracle, value, tables) = prepare(&truth, pair, 3)?;
    let [x, y] = oracle.reset;
    close(value, x);
    assert_eq!(d.score(&truth, pair, None)?, y);
    let audit = trace(&truth, pair, &d, &tables)?;
    close(audit.initial, x - y);
    close(audit.lookups, 3.);
    close(
        audit.different + audit.revisit + audit.later + audit.gain,
        0.,
    );
    Ok(())
}

#[test]
fn the_first_payment_after_512_steps_cannot_break_a_tie() -> Result<()> {
    let end = STEPS + 1;
    let mut states = vec![vec![
        vec![Branch::new(1., end, 0.)],
        vec![Branch::new(1., 1, 0.)],
    ]];
    for s in 1..end {
        states.push(vec![
            vec![Branch::new(1., s + 1, f64::from(s == STEPS))],
            vec![],
        ]);
    }
    states.push(vec![vec![], vec![]]);
    let model = Mdp::new(0, states)?;
    let mut old = vec![Some(0); end];
    old.push(None);
    let mut new = old.clone();
    *new.first_mut().ok_or("missing opening")? = Some(1);
    let (d, value, _) = prepare(&model, [&old, &new], STEPS)?;
    assert!(!d.long);
    assert_eq!(d.reset, [0.; 2]);
    assert_eq!(value, 0.);
    let longer = model.evaluate_policy(&new, GAMMA, STEPS + 1)?;
    assert!(longer.first().is_some_and(|&x| x > 0.));
    Ok(())
}
