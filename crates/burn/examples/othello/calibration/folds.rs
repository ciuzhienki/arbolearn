//! Generate readout features on positions excluded from head fitting.
//! Group by exactly the root and child observations used in calibration.

use super::*;

#[derive(Clone, Copy)]
pub(in super::super) struct Labels<'a> {
    pub(in super::super) rows: &'a [Case],
    pub(in super::super) folds: Option<&'a CrossFit>,
}

pub(in super::super) struct CrossFit {
    pub(in super::super) assignment: Vec<usize>,
    pub(in super::super) models: Vec<Heads>,
}

fn assign(rows: &[Case], count: usize) -> Result<Vec<usize>> {
    let keys = rows
        .iter()
        .map(|case| {
            let mut keys = Vec::with_capacity(case.outcomes.len() + 1);
            keys.push(diagnosis::observation(case.root.state));
            for i in 0..case.outcomes.len() {
                keys.push(diagnosis::observation(case.child(i)?.0));
            }
            Ok(keys)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(arbolearn_validation::grouped_folds(count, keys)?)
}

impl CrossFit {
    pub(in super::super) fn parse(
        args: &[String],
        heads: Option<Settings>,
    ) -> Result<(Option<usize>, &[String])> {
        if !args.first().is_some_and(|flag| flag == "--cross-fit") {
            return Ok((None, args));
        }
        if let [_, size, rest @ ..] = args
            && rest.first().is_some_and(|flag| flag == "--fit-readout")
            && heads.is_some()
        {
            let count = size.parse::<usize>()?;
            if count >= 2 {
                return Ok((Some(count), rest));
            }
        }
        Err("use a head fit followed by --cross-fit K --fit-readout, with K at least two".into())
    }

    pub(in super::super) fn fit<M>(
        model: &Prediction<M, Planes>,
        rows: &[Case],
        views: Views,
        settings: Settings,
        count: usize,
    ) -> Result<Self> {
        let assignment = assign(rows, count)?;
        let mut models = Vec::with_capacity(count);
        for fold in 0..count {
            let fit = rows
                .iter()
                .zip(&assignment)
                .filter(|&(_, &id)| id != fold)
                .map(|(row, _)| row.clone())
                .collect::<Vec<_>>();
            println!(
                "cross_fit={}/{} train={} excluded={}",
                fold + 1,
                count,
                fit.len(),
                rows.len() - fit.len()
            );
            models.push(Heads::fit(model, &fit, views, settings)?);
        }
        Ok(Self { assignment, models })
    }
}

#[test]
fn split_keeps_symmetric_observations_and_shared_children_together() -> Result<()> {
    let mut cases = dataset(18, 25191)?;
    let duplicate = cases.first().ok_or("no rows")?.clone();
    cases.push(duplicate);
    let ids = assign(&cases, 3)?;
    assert_eq!(ids.first(), ids.last());
    for fold in 0..3 {
        let (mut left, mut right) = (vec![], vec![]);
        for (case, &id) in cases.iter().zip(&ids) {
            if id == fold {
                left.push(case.clone());
            } else {
                right.push(case.clone());
            }
        }
        assert!(!left.is_empty() && !right.is_empty());
        diagnosis::check_split(&left, &right)?;
    }
    Ok(())
}

#[test]
fn options_require_both_stages() -> Result<()> {
    let settings = Some(Fit::Affine.into());
    for bad in [
        "--cross-fit",
        "--cross-fit 2 --readouts",
        "--cross-fit 1 --fit-readout",
    ] {
        let args = bad.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert!(CrossFit::parse(&args, settings).is_err());
    }
    let args = ["--cross-fit", "3", "--fit-readout", "--value-errors"].map(String::from);
    assert!(CrossFit::parse(&args, None).is_err());
    assert_eq!(
        CrossFit::parse(&args, settings)?,
        (Some(3), args.split_at(2).1)
    );
    Ok(())
}
