//! Regression cases for a one-feature projection span, with and without a restart.

use super::*;

#[test]
fn one_feature_dispatches_to_the_original_batch() -> Result<()> {
    let data = Case {
        task: Task::Inventory,
        seed: 1516003,
        steps: 12,
    }
    .data()?;
    let mut rows = stream(&data, "four")?;
    let env = Task::Inventory.model()?;
    // Orders 0 to 3 with demand equal to the order all return to zero stock.
    for i in [0, 1, 31].into_iter().chain(32..64).chain(288..320) {
        for (a, row) in rows[i].iter_mut().enumerate() {
            let next = &env.outcomes(0, a).ok_or("missing order")?[a];
            assert_eq!(next.next, 0);
            row.observation = Discrete::new(&data.features[0], data.legal[0].clone());
            row.action = a;
            row.next.observation = Discrete::new(&data.features[0], data.legal[0].clone());
            row.next.reward = f64::from(next.reward as f32);
        }
    }
    let weights = initial(&data, 0)?;
    let (_, reference) = timed(&data, &rows, &weights, "cursor", &SPANS)?;
    let greedy = |result: &Evidence| -> Result<_> {
        Ok((
            actions(&data, &result.models.0)?,
            actions(&data, &result.models.1)?,
        ))
    };
    for arm in ARMS.into_iter().skip(1).chain(["resume"]) {
        let (time, output) = timed(&data, &rows, &weights, arm, &[32, 8, 16, 32])?;
        assert!(output == reference, "{arm}");
        assert_eq!(greedy(&reference)?, greedy(&output)?);
        let (tables, steps) = match arm {
            "repeat" => (0, 0),
            "short" => (8, 64),
            "medium" => (4, 64),
            "resume" => (4, 65),
            _ => (2, 64),
        };
        assert_eq!(time["work"]["discarded_tables"], tables, "{arm}");
        assert_eq!(time["work"]["fallback_updates"], steps, "{arm}");
    }
    for live in [1, 3] {
        let mut short = stream(&data, "four")?;
        for row in &mut short[0][live..] {
            row.next.end = End::Terminated;
            row.next.discount = 0.;
            row.next.observation.actions.clear();
        }
        let err = packed(&data, &short).err().ok_or("unexpected live count")?;
        assert_eq!(err.to_string(), "batch outside the guard contract");
    }
    rows[0].truncate(1);
    assert!(packed(&data, &rows).is_err());
    Ok(())
}

#[test]
fn projection_matches_every_position_across_table_sizes() -> Result<()> {
    let data = Case {
        task: Task::Inventory,
        seed: 1516003,
        steps: 12,
    }
    .data()?;
    let model = initial(&data, 0)?;
    let shape = super::super::Shape {
        input: 13,
        width: 127,
        output: 5,
    };
    let weights = shape.pack(&model);
    let mut reference = Vec::new();
    for x in &data.features {
        let mut out = vec![0.; 4 * 127];
        shape.hidden(&weights, &x.repeat(4), &mut out);
        reference.push(out[..127].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    for n in (2..=13).chain([16]) {
        for start in 0..13 {
            let input = data
                .features
                .iter()
                .cycle()
                .skip(start)
                .take(n)
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let mut out = vec![0.; n * 127];
            shape.hidden(&weights, &input, &mut out);
            for (i, actual) in out.as_chunks::<127>().0.iter().enumerate() {
                assert!(
                    actual
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(reference[(start + i) % 13].iter().copied())
                );
            }
        }
    }
    Ok(())
}
