use super::*;

#[test]
fn messages_match_enumeration_with_missing_children() -> Result<()> {
    for n in 0..=WIDTH {
        for mask in 0..(1_u32 << n) {
            let children = (0..n)
                .map(|a| Branch::new(a, if mask & (1 << a) == 0 { 0.2 } else { 0.8 }))
                .collect::<Vec<_>>();
            let likelihood = |exception: Option<u8>| {
                children
                    .iter()
                    .map(|b| {
                        if Some(b.action) == exception {
                            b.value
                        } else {
                            1. - b.value
                        }
                    })
                    .product::<f64>()
            };
            for h in [-0.6, 0., 0.6] {
                let win = (1. + h) * (0..WIDTH).map(|a| likelihood(Some(a))).sum::<f64>()
                    / f64::from(WIDTH);
                let loss = (1. - h) * likelihood(None);
                let actual = loss_probability(h, &children)?;
                assert!((actual - loss / (win + loss)).abs() < 1e-14);
            }
        }
    }
    let loss = Branch::new(0, 1.);
    assert!(loss_probability(-1., &[loss]).is_err());
    assert!(loss_probability(0., &[loss, loss]).is_err());
    for h in [f64::NAN, f64::INFINITY, -1.01, 1.01] {
        assert!(loss_probability(h, &[]).is_err());
        assert!(loss_probability(0., &[Branch::new(0, h)]).is_err());
    }
    let tiny = Branch::new(0, f64::from_bits(1));
    let zero = Branch::new(1, 0.);
    assert_eq!(loss_probability(1., &[tiny, zero, zero, zero])?, 0.);
    assert!(loss_probability(1., &[zero; 4]).is_err());
    Ok(())
}

#[test]
fn exact_predictions_preserve_the_winning_move_in_partial_trees() -> Result<()> {
    for c in [std::f64::consts::SQRT_2, 16.] {
        for visits in [4, 10, 50, 100] {
            let mut counts = Counts::default();
            for seed in 0..16 {
                trial(Position::new(seed), c, 0., visits, &mut counts)?;
            }
            let [
                _,
                _,
                _,
                kept,
                posterior,
                _,
                _,
                anchored,
                _,
                blend,
                covered,
                scaled,
            ] = counts.correct;
            assert_eq!([kept, posterior, anchored, blend, scaled], [16; 5]);
            if c == std::f64::consts::SQRT_2 && visits == 50 {
                assert_eq!(covered, 0);
                assert_eq!(counts.cutoffs.reversals, 16);
                assert_eq!(counts.cutoffs.levels.map(|d| d.hits), [16, 16, 0, 0, 0, 0]);
            }
        }
    }
    Ok(())
}

#[test]
fn comparing_readouts_together_preserves_close_decisions() -> Result<()> {
    let rules = policies();
    for seed in 0..32 {
        let tree = search(Position::new(seed), std::f64::consts::SQRT_2, 0.2, 50)?;
        let out = tree.outcome();
        let targets = out.tree_targets_many(&rules)?;
        assert_eq!(targets.len(), rules.len());
        for (rule, target) in rules.into_iter().zip(targets) {
            assert_eq!(target, out.tree_targets(rule)?, "seed {seed}, {rule:?}");
        }
    }
    Ok(())
}
