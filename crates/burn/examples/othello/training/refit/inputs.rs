//! Decode a training archive and check it against the reconstructed positions and schedule.

use super::*;

// Keep the two binary planes in 16 bytes per position. Decode one row at a time and check the original numbers before narrowing them.
#[derive(serde::Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub(super) struct PlanesRecord {
    own: u64,
    opp: u64,
}

impl TryFrom<Vec<f64>> for PlanesRecord {
    type Error = &'static str;

    fn try_from(row: Vec<f64>) -> std::result::Result<Self, Self::Error> {
        if row.len() != 128 || row.iter().any(|&v| v != 0. && v != 1.) {
            return Err("expected 64 pairs of binary features");
        }
        let mut own = 0;
        let mut opp = 0;
        for (i, &[a, b]) in row.as_chunks::<2>().0.iter().enumerate() {
            own |= (a as u64) << i;
            opp |= (b as u64) << i;
        }
        Ok(Self { own, opp })
    }
}

pub(super) type FitArchive = Archive<Vec<PlanesRecord>, Vec<f32>>;

fn observations<'a>(
    supplied: Option<Vec<PlanesRecord>>,
    key: &str,
    boards: impl Iterator<Item = &'a Othello>,
) -> Result<()> {
    let rows = supplied.ok_or_else(|| format!("missing {key}"))?;
    let mut n = 0;
    for (i, state) in boards.enumerate() {
        let actual = rows
            .get(i)
            .ok_or_else(|| format!("missing {key} row {i}"))?;
        if actual.own != state.own() || actual.opp != state.opp() {
            return Err(format!("{key} disagrees with the game at row {i}").into());
        }
        n += 1;
    }
    if rows.len() != n {
        return Err(format!("unexpected row count for {key}").into());
    }
    Ok(())
}

fn vector(raw: Option<Vec<f32>>, key: &str, n: usize) -> Result<Vec<f32>> {
    let values = raw.ok_or_else(|| format!("missing {key}"))?;
    check(key, &values, n)?;
    Ok(values)
}

impl Inputs {
    pub(super) fn parse(mut row: FitArchive) -> Result<Self> {
        let record = Record::take(&mut row)?;
        let schedule = schedule(&row.metadata, &record)?;
        observations(
            row.features,
            "features",
            record
                .training
                .iter()
                .chain(&record.test)
                .map(|c| &c.root.state),
        )?;
        observations(
            row.value_features,
            "value_features",
            schedule.examples.iter().map(|(s, _)| s),
        )?;
        let labels = row
            .metadata
            .get("value_labels")
            .and_then(Value::as_array)
            .ok_or("missing value labels")?;
        let expected = schedule
            .examples
            .iter()
            .map(|(s, v)| Some(v.of(s.to_move())));
        if !labels.iter().map(Value::as_f64).eq(expected) {
            return Err("value labels disagree with recorded positions".into());
        }
        let n = record.config.parameters()?;
        check("final", &record.weights, n)?;
        let initial = vector(row.weights, "weights", n)?;
        let first = vector(row.first, "first", n)?;
        let losses = vector(row.losses, "losses", schedule.policy.len())?;
        Ok(Self {
            record,
            schedule,
            initial,
            first,
            losses,
        })
    }
}
