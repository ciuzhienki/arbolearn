use super::*;

#[test]
fn separate_smoke_positions_follow_the_existing_solver_and_filter() {
    let sample = panel(4, 6, 233);
    let expected = positions::endgames_with_threads(4, 6, 233, 1);
    assert!(sample.iter().map(|(_, p)| p).eq(&expected));
    let mut seen = HashSet::new();
    for (_, p) in sample {
        let board = p.state();
        assert!(seen.insert(board));
        assert_eq!((board.own() | board.opp()).count_zeros(), 6);
        assert_eq!(p.values, othello::solver::Solver::new().values(&board));
        assert!(p.values.iter().any(|&(m, _)| !p.optimal(m)));
    }
}

#[test]
fn leaf_predictions_follow_board_identity_in_any_batch_order() {
    let a = Othello::new();
    let mut b = a;
    b.play(a.pick(991).unwrap());
    let seed = 812;
    let mut eval = Leaves {
        seed,
        ..Leaves::default()
    };
    let mut rows = Vec::new();
    eval.evaluate(&[&a, &b], &mut rows);
    let plies = eval.plies;
    let mut reordered = Vec::new();
    eval.evaluate(&[&b, &a], &mut reordered);
    assert!(reordered.iter().rev().eq(&rows));
    assert_eq!((eval.rows, eval.plies), (4, 2 * plies));
    assert!(plies > 0);
    for (board, row) in [a, b].into_iter().zip(rows) {
        let mut rng = leaf_rng(&board, seed);
        assert_eq!(row.value.0, f64::from(board.rollout(&mut rng)));
        assert!(row.priors.iter().all(|p| *p == 1.));
    }
    assert_ne!(leaf_rng(&a, seed), leaf_rng(&a, seed + 1));
    // The disc on B1 cannot capture A1, so the player on B1 must pass.
    let mut passed = Othello::from_parts(2, 1, 1, 0);
    passed.play(::othello::PASS);
    let fresh = Othello::from_parts(1, 2, 0, 0);
    assert_eq!(fresh.move_mask(), passed.move_mask());
    assert_ne!(leaf_rng(&fresh, seed), leaf_rng(&passed, seed));
}

#[test]
fn exact_loss_uses_the_movers_result_and_accepts_tied_winners() -> Result<()> {
    let values = [(1, 1), (4, 0), (6, -1), (9, 1)];
    assert_eq!(score(&values, 9)?, (1, 0));
    assert_eq!(score(&values, 4)?, (0, 1));
    assert_eq!(score(&values, 6)?, (-1, 2));
    assert_eq!(score(&[(0, 0), (5, -1)], 5)?, (-1, 1));
    assert!(score(&values, 33).is_err());
    Ok(())
}

#[test]
fn the_flag_changes_order_without_changing_the_legal_set() -> Result<()> {
    let (_, p) = panel(1, 6, 326).pop().ok_or("missing smoke position")?;
    let state = p.state();
    let mut seeds = Rng::new(333);
    let mut changed = false;
    for _ in 0..8 {
        let pair = Seeds::next(&mut seeds);
        let mut previous = None;
        for budget in [32, 128] {
            let stable = decision(state, &p.values, pair, budget, false)?;
            let shuffled = decision(state, &p.values, pair, budget, true)?;
            changed |= stable.order != shuffled.order;
            if let Some(order) = previous.replace(shuffled.order.clone()) {
                assert_eq!(shuffled.order, order);
            }
            for row in [&stable, &shuffled] {
                assert_eq!(row.hit, p.optimal(row.action));
                assert!(row.evaluations > 0 && row.plies > 0);
                assert!(row.evaluations as usize <= row.nodes);
                assert_eq!(row.order.len(), p.values.len());
            }
            assert_eq!(shuffled, decision(state, &p.values, pair, budget, true)?);
        }
    }
    assert!(changed);
    Ok(())
}
