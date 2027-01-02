use arbolearn::root::Rule;
use arbolearn_validation::{Error, PairedGate};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn challengers_compete_with_the_same_fallback() -> Result {
    let gate = PairedGate::new(-1.0..=1., 0.05)?;
    let controllers = [0, 1, 2, 3, 4];
    let rows = vec![[-1., 0.98, -1., 1., 1.]; 128];
    let evaluate = |&id: &usize, row: &[f64; 5]| Ok::<_, ()>(row[id]);
    let race = gate.race_on(controllers, &rows, evaluate)?;
    let screen = gate.screen_on(&controllers, &rows, evaluate)?;
    assert_eq!(race.index, 1);
    assert_eq!(screen.incumbents().collect::<Vec<_>>(), [0, 1, 1, 3, 3]);
    assert_eq!(
        screen.eligible().map(|b| b.action).collect::<Vec<_>>(),
        [0, 1, 3, 4]
    );
    assert_eq!(screen.branches().len(), 5);
    assert!(screen.branches().iter().all(|b| b.visits == 128));
    assert_eq!(screen.log_evidence(0), None);
    assert_eq!(screen.log_evidence(5), None);
    assert_eq!(screen.log_evidence(2), Some(0.));
    assert!(
        screen
            .log_evidence(1)
            .is_some_and(|v| v >= screen.log_threshold())
    );
    let best = screen.targets_with(Rule::Argmax)?;
    assert_eq!(best.policy, [(0, 0.), (1, 0.), (3, 1.), (4, 0.)]);
    assert_eq!(best.value, Some(1.));
    assert_eq!(
        screen.targets_with(Rule::GREEDY)?.policy,
        [(0, 0.), (1, 0.), (3, 0.5), (4, 0.5)]
    );
    Ok(())
}

#[test]
fn singleton_and_margin_keep_the_fallback() -> Result {
    let gate = PairedGate::new(0.0..=1., 0.05)?.with_margin(0.25)?;
    for controllers in [&[0.5][..], &[0.5, 0.75], &[0.5, 0.25, 0.5, 0.75]] {
        let result = gate.screen_on(controllers, &[(); 128], |&v, _| Ok::<_, ()>(v))?;
        assert_eq!(result.targets_with(Rule::Argmax)?.policy, [(0, 1.)]);
        assert!(result.incumbents().all(|i| i == 0));
    }
    Ok(())
}

#[test]
fn validates_every_row_even_after_large_early_gains() -> Result {
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    let rows = (0..128).collect::<Vec<_>>();
    for invalid in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        let result = gate.screen_on(&[0., 1.], &rows, |&v, &i| {
            Ok::<_, ()>(if v == 1. && i == 127 { invalid } else { v })
        });
        assert_eq!(
            result,
            Err(Error::OutOfRange {
                index: 1,
                episode: 127
            })
        );
    }
    let fail = |_: &i32, _: &i32| Err("trial");
    assert_eq!(gate.screen_on(&[1], &[], fail), Err(Error::Empty));
    assert_eq!(gate.screen_on(&[], &rows, fail), Err(Error::Empty));
    assert_eq!(
        gate.screen_on(&[1], &rows, fail),
        Err(Error::Evaluation {
            index: 0,
            error: "trial"
        })
    );
    Ok(())
}
