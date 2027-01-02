//! Resume a masked search policy and a critic in fixed player coordinates.
use crate::{
    _capture::groups::sequence::resume::Session,
    Checkpoint, Device, Error, Mlp,
    planning::{PolicyValue, Position, Target},
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 5e-5 * (1. + expected.abs()),
        "got {actual}, expected {expected}"
    );
}

fn compare(actual: &PolicyValue<Mlp>, expected: &PolicyValue<Mlp>) -> Result<(), Error> {
    let a = actual.model().export()?.data;
    let b = expected.model().export()?.data;
    assert_eq!(a.len(), b.len());
    for (x, y) in a.into_iter().zip(b) {
        close(x, y);
    }
    Ok(())
}

#[test]
fn masked_policy_resumes_with_mixed_values() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::cuda(0);
    let learner = |seed| PolicyValue::indexed(Mlp::new(2, 7, 5, &device, seed)?, 2, &device, 0.002);
    let a = Target {
        position: Position {
            features: &[0.25, 0.5],
            legal: &[2, 0],
        },
        policy: &[0.25, 0., 0.75],
        value: &[0.5, -0.125],
    };
    let b = Target {
        position: Position {
            features: &[-0.5, 0.25],
            legal: &[1, 0],
        },
        policy: &[0.625, 0.375, 0.],
        value: &[-0.75, 0.25],
    };
    let c = Target {
        position: Position {
            features: &[0.75, -0.25],
            legal: &[1, 2],
        },
        policy: &[0., 0.5, 0.5],
        value: &[0.25, 0.875],
    };
    for (mixed, width) in [(false, 2), (true, 3)] {
        let mut ordinary = learner(7)?;
        let mut data = Vec::new();
        for [x, y, z] in [
            [a, b, c],
            [b, c, a],
            [b, b, c],
            [c, c, a],
            [c, a, b],
            [a, a, b],
        ] {
            let rows = [&x, &y];
            data.push(if mixed {
                let values = [
                    (z.position.features, z.value),
                    (x.position.features, x.value),
                ];
                ordinary.prepare_mixed_indexed(&rows, &values, 0.375)?
            } else {
                ordinary.prepare_indexed(&rows, None)?
            });
        }
        let warm = ordinary.prepare_indexed(&[&c, &b, &a], None)?;
        for _ in 0..3 {
            ordinary.update_prepared(&warm)?;
        }
        let mut live = learner(13)?;
        live.restore(&ordinary.checkpoint()?)?;
        let mut session = Session::new(&mut live, &data, width)?;
        let mut clock = 3;
        assert_eq!(session.clock(), clock);
        // A short window must use the tail of the report buffers. Alternate
        // lengths and repeat an input group without reusing its earlier loss.
        let orders: &[&[usize]] = if mixed {
            &[&[1], &[0], &[1, 0]]
        } else {
            &[&[2], &[1], &[0], &[2, 0], &[0, 2, 0], &[1, 0]]
        };
        for &order in orders {
            let steps = width * order.len();
            let rates: Vec<_> = (1..=steps).map(|i| 0.006 / (clock + i) as f64).collect();
            let losses = if let [group] = order {
                session.advance(*group, &rates)?
            } else {
                session.window(order, &rates)?
            };
            let expected = order
                .iter()
                .flat_map(|&group| data.iter().skip(group * width).take(width))
                .zip(rates)
                .map(|(batch, rate)| ordinary.update_prepared_with_rate(batch, rate))
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(losses.len(), steps);
            assert_eq!(expected.len(), steps);
            for (loss, reference) in losses.into_iter().zip(expected) {
                close(f64::from(loss), f64::from(reference));
            }
            clock += steps;
            assert_eq!(session.clock(), clock);
            compare(session.learner(), &ordinary)?;
        }
        drop(session);
        let mut restored = learner(17)?;
        let bytes = live.checkpoint()?.to_bytes()?;
        restored.restore(&Checkpoint::from_bytes(bytes)?)?;
        compare(&restored, &ordinary)?;
        let expected = ordinary.update_prepared(&warm)?;
        for candidate in [&mut live, &mut restored] {
            close(
                f64::from(candidate.update_prepared(&warm)?),
                f64::from(expected),
            );
            compare(candidate, &ordinary)?;
        }
    }
    Ok(())
}
