use super::*;

fn inventory() -> Result<Problem> {
    Case {
        task: Task::Inventory,
        seed: 1532063,
        steps: 12,
    }
    .data()
}

#[test]
fn change_follows_the_probe() -> Result<()> {
    let data = inventory()?;
    let a = stream(&data, "mix")?;
    let b = stream(&data, "change")?;
    let keys = |batch: &[Sample<'_>]| {
        batch
            .iter()
            .map(|r| {
                let stock = r.observation.state.iter().position(|x| *x == 1.);
                (stock, r.action, r.next.reward.to_bits())
            })
            .collect::<Vec<_>>()
    };
    for (x, y) in a.iter().zip(&b).take(2) {
        assert_eq!(keys(x), keys(y));
    }
    assert!(a.iter().zip(&b).any(|(x, y)| keys(x) != keys(y)));
    for (x, y) in a
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(b.as_chunks::<BLOCK>().0)
    {
        assert!(x.iter().chain(y).all(|rows| rows.len() == x[0].len()));
    }
    Ok(())
}

#[test]
fn all_policies_match_the_cursor_on_variable_batches() -> Result<()> {
    let data = inventory()?;
    for task in ["mix", "change"] {
        let rows = stream(&data, task)?;
        let weights = initial(&data, 0)?;
        let (_, baseline) = timed(&data, &rows, &weights, "cursor", &SPANS)?;
        for arm in ARMS.into_iter().skip(1).chain(["resume"]) {
            let (timing, output) = timed(&data, &rows, &weights, arm, &SPANS)?;
            assert!(output == baseline, "{arm}");
            assert_eq!(
                timing["work"]["restored"],
                if arm == "resume" { 3 } else { 0 }
            );
        }
        assert!(timed(&data, &rows, &weights, "static", &[3; 4]).is_err());
    }
    Ok(())
}

#[test]
fn known_limit_avoids_a_probe() -> Result<()> {
    let data = inventory()?;
    let rows = stream(&data, "sixteen")?;
    let weights = initial(&data, 0)?;
    let (baseline, _) = timed(&data, &rows, &weights, "full", &SPANS)?;
    for arm in ["one", "pair", "union", "scan"] {
        let (trial, _) = timed(&data, &rows, &weights, arm, &SPANS)?;
        for name in ["checks", "lookups", "payload", "decisions", "refreshes"] {
            assert_eq!(baseline["work"][name], trial["work"][name]);
        }
        assert_eq!(trial["work"]["checks"], 0);
    }
    Ok(())
}
