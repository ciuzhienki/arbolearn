use arbolearn::root;
use arbolearn_validation::{PairedGate, PanelError};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn require_evidence_against_the_previous_winner() -> Result {
    let mut panel = PairedGate::new(0. ..=1., 0.05)?.budget_panel(&[8, 8, 16, 16, 32])?;
    // One test within the first tier, four in each of the next two.
    assert!((panel.log_threshold() - (9.0_f64 / 0.05).ln()).abs() < 1e-12);
    for i in 0..100 {
        panel.observe(&[0., f64::from(i < 80), f64::from(i < 81), 0., 1.])?;
    }
    let fixed = panel.baseline().screen()?;
    assert_eq!(fixed.incumbents().collect::<Vec<_>>(), [0, 1, 2, 2, 4]);
    let choices = panel.choices()?;
    assert_eq!(
        choices
            .iter()
            .map(|c| (c.ceiling, c.incumbent, c.index, c.log_evidence.is_some()))
            .collect::<Vec<_>>(),
        [(8, 0, 1, true), (16, 1, 1, false), (32, 1, 4, true)]
    );
    Ok(())
}

#[test]
fn all_challengers_at_one_cost_face_the_same_incumbent() -> Result {
    let gate = PairedGate::new(0. ..=1., 0.05)?;
    for (a, b, winner) in [(0.9, 0.91, 3), (0.91, 0.9, 2), (0.9, 0.9, 2)] {
        let mut panel = gate.budget_panel(&[0, 1, 2, 2])?;
        for _ in 0..96 {
            panel.observe(&[0., 0.5, a, b])?;
        }
        assert_eq!(
            panel.choices()?.last().map(|c| (c.incumbent, c.index)),
            Some((1, winner))
        );
    }
    Ok(())
}

#[test]
fn compare_every_prefix_to_separate_paired_screens() -> Result {
    let gate = PairedGate::new(-1. ..=1., 0.05)?.with_margin(0.08)?;
    let mut panel = gate.budget_panel(&[1, 1, 2, 2, 2, 4, 4])?;
    let rows = [
        [-1., -0.5, -1., 0.25, 0.125, 0.375, 1.],
        [-1., 0., -0.5, 0.5, 0., 0.25, 0.75],
    ];
    let mut prefix = vec![];
    for row in rows.into_iter().cycle().take(128) {
        panel.observe(&row)?;
        prefix.push(row);
        let mut current = 0;
        for (tier, choice) in [1..2, 2..5, 5..7].into_iter().zip(panel.choices()?) {
            assert_eq!(choice.incumbent, current);
            let mut best = current;
            let mut evidence = None;
            for candidate in tier {
                let pair = gate.screen_on(&[current, candidate], &prefix, |&i, r| {
                    r.get(i).copied().ok_or(())
                })?;
                let log = pair.log_evidence(1).ok_or("missing test")?;
                let score = |slot: usize| prefix.iter().filter_map(|r| r.get(slot)).sum::<f64>();
                if log >= panel.log_threshold() && score(candidate) > score(best) {
                    best = candidate;
                    evidence = Some(log);
                }
            }
            assert_eq!((choice.index, choice.log_evidence), (best, evidence));
            current = best;
        }
    }
    assert_eq!(panel.choices()?.last().map(|c| c.index), Some(6));
    Ok(())
}

#[test]
fn invalid_costs_and_rows_are_rejected_without_affecting_the_prefix() -> Result {
    let gate = PairedGate::new(0. ..=1., 0.05)?;
    assert!(matches!(gate.budget_panel(&[]), Err(PanelError::Empty)));
    assert!(matches!(
        gate.budget_panel(&[1, 2, 1]),
        Err(PanelError::DecreasingCost { index: 2 })
    ));
    let mut only = gate.budget_panel(&[0])?;
    assert_eq!(only.choices(), Err(root::Error::NoVisits));
    only.observe(&[0.])?;
    assert_eq!(only.choices()?.first().map(|c| c.index), Some(0));
    let mut panel = gate.budget_panel(&[1, 1, 2])?;
    for _ in 0..64 {
        panel.observe(&[0., 0.5, 1.])?;
    }
    let before = panel.choices()?;
    for row in [&[0., 0.][..], &[0., 0., -1.], &[0., 0., f64::NAN]] {
        assert!(panel.observe(row).is_err());
        assert_eq!(panel.rows(), 64);
        assert_eq!(panel.choices()?, before);
    }
    Ok(())
}
