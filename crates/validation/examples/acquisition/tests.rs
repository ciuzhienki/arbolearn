use super::*;

#[test]
fn the_teacher_compares_eight_step_commitments() -> Result<()> {
    assert_eq!(LABEL_COST, 24);
    // Zero torque has the best immediate reward at all three starts.
    assert_eq!(label([1., 0., 0.])?.1, 0);
    assert_eq!(label([1., 0., 1.])?.1, 1);
    assert_eq!(label([1., 0., -1.])?.1, 2);
    let model = Model::from_weights([[0.; 3]; 4])?;
    let (loss, accuracy) = evaluate(&model, &[([1.; 4], 1)])?;
    assert!((loss - 1. / 3.).abs() < 1e-14);
    assert_eq!(accuracy, 0.);
    Ok(())
}

#[test]
fn one_paid_query_removes_one_public_observation_and_keeps_the_review_set() -> Result<()> {
    let mut bill = Bill::default();
    let mut trial = Trial::new(7, &mut bill)?;
    let original = trial.validation.clone();
    let before = trial.loss;
    assert_eq!(bill.cost(), SETUP);
    assert_eq!(bill.labels, WARM + REVIEW);
    let cost = trial.quote(Pick::Uncertain, 1).ok_or("missing quote")?;
    let mut left = cost.get() - 1;
    assert!(Reservation::charge(&mut left, cost).is_none());
    assert_eq!(left, cost.get() - 1);
    assert_eq!(bill.selection, 0);
    assert_eq!(trial.pool.price(Pick::Uncertain), POOL);
    left += 1;
    let ticket = Reservation::charge(&mut left, cost).ok_or("unaffordable")?;
    let (used, gain) = trial.buy(Pick::Uncertain, 1, &mut bill)?;
    assert_eq!(ticket.settle(used), Some(0));
    assert_eq!(left, 0);
    assert_eq!(trial.pool.price(Pick::Uncertain), POOL - 1);
    assert_eq!(bill.labels, WARM + REVIEW + 1);
    assert_eq!(bill.selection, POOL);
    assert_eq!(trial.validation, original);
    assert_eq!(gain, before - evaluate(&trial.model, &original)?.0);
    Ok(())
}

#[test]
fn paired_schedules_buy_the_same_number_of_labels_and_report_their_overhead() -> Result<()> {
    for rule in RULES {
        let mut bill = Bill::default();
        let _fit = train(1, rule, &mut bill)?;
        assert_eq!(bill.inputs, WARM + POOL + REVIEW);
        assert_eq!(bill.labels, WARM + BUY + REVIEW);
        assert_eq!(bill.fit_rows, (WARM..=WARM + BUY).sum::<usize>());
        assert_eq!(bill.reviews, (BUY + 1) * REVIEW);
        assert!(bill.cost() <= BUDGET);
        match rule {
            Rule::Random => assert_eq!((bill.draws, bill.selection), (BUY, 0)),
            Rule::Uncertain => {
                assert_eq!(bill.selection, (0..BUY).map(|i| POOL - i).sum::<usize>())
            }
            Rule::Cycle => assert_eq!(bill.quotes, BUY),
            Rule::Adaptive | Rule::Zero | Rule::Calibrated(_) => {
                assert_eq!(bill.quotes, 2 * BUY - 1);
            }
        }
    }
    Ok(())
}

#[test]
fn tracing_preserves_the_schedule_and_coverage_precedes_feedback() -> Result<()> {
    let mut original = Bill::default();
    let (_, loss) = train(3, Rule::Adaptive, &mut original)?;
    let mut warm = None;
    for rule in [Rule::Adaptive, Rule::Zero, Rule::Calibrated(0.02)] {
        let mut bill = Bill {
            trace: Some(feedback::Trace::default()),
            ..Bill::default()
        };
        let (_, review) = train(3, rule, &mut bill)?;
        let trace = bill.trace.take().ok_or("missing trace")?;
        assert_eq!(trace.purchases.len(), BUY);
        let first = trace.purchases.get(..2).ok_or("missing coverage")?;
        assert_eq!(first, *warm.get_or_insert(first.to_vec()));
        assert_eq!(bill.quotes, 2 * BUY - 1);
        if rule == Rule::Adaptive {
            assert_eq!(original, bill);
            assert_eq!(loss, review);
        }
    }
    Ok(())
}
