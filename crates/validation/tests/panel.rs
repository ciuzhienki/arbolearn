use arbolearn::root::{self, Rule};
use arbolearn_validation::{PairedGate, PanelError};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn every_prefix_matches_the_column_major_screen() -> Result {
    let m = f64::MAX / 2.;
    let gate = PairedGate::new(-m..=m, 0.025)?.with_margin(m * 0.01)?;
    let mut panel = gate.panel(4)?;
    let rows = [[-m, 1., m, -m], [-m, m, m, m], [-m, -m, m, m]];
    let mut prefix = vec![];
    for row in rows.into_iter().cycle().take(96) {
        panel.observe(&row)?;
        prefix.push(row);
        assert_eq!(panel.rows(), prefix.len() as u64);
        let batch = gate.screen_on(&[0, 1, 2, 3], &prefix, |&i, row| {
            row.get(i).copied().ok_or(())
        })?;
        let streaming = panel.screen()?;
        assert_eq!(streaming, batch);
        for rule in [Rule::Visits, Rule::Argmax, Rule::GREEDY] {
            assert_eq!(streaming.targets_with(rule)?, batch.targets_with(rule)?);
        }
    }
    assert_eq!(
        panel.screen()?.branches().get(1).map(|b| b.value),
        Some(1. / 3.)
    );
    Ok(())
}

#[test]
fn failed_rows_do_not_change_scores_or_evidence() -> Result {
    let gate = PairedGate::new(0. ..=1., 0.05)?;
    assert!(matches!(gate.panel(0), Err(PanelError::Empty)));
    assert!(matches!(gate.panel(usize::MAX), Err(PanelError::Capacity)));
    let mut panel = gate.panel(3)?;
    assert_eq!(panel.screen(), Err(root::Error::NoVisits));
    panel.observe(&[0.25, 1., 0.])?;
    let before = panel.screen()?;
    for width in [0, 2, 4] {
        assert_eq!(
            panel.observe(&vec![0.; width]),
            Err(PanelError::Width {
                expected: 3,
                actual: width
            })
        );
    }
    for x in [f64::NAN, f64::INFINITY, -1., 1_f64.next_up()] {
        assert_eq!(
            panel.observe(&[1., 0., x]),
            Err(PanelError::OutOfRange {
                index: 2,
                episode: 1
            })
        );
        assert_eq!(panel.screen()?, before);
        assert_eq!(panel.rows(), 1);
    }
    panel.observe(&[0.5, 0., 1.])?;
    assert_eq!(panel.rows(), 2);
    assert_eq!(before.branches().first().map(|b| b.visits), Some(1));
    let mut only = gate.panel(1)?;
    only.observe(&[0.25])?;
    assert_eq!(only.screen()?.targets_with(Rule::Argmax)?.policy, [(0, 1.)]);
    Ok(())
}
