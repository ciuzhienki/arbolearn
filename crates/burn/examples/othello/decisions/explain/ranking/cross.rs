//! Read each training tree with heads fitted outside its fold.

use super::*;

pub(super) fn evidence_for_folds<M>(
    network: &Prediction<M, Planes>,
    train: &[Indexed<'_>],
    folds: &calibration::CrossFit,
    budget: u32,
    views: Views,
    block: usize,
) -> Result<Vec<Root>> {
    let mut rows = Vec::with_capacity(train.len());
    for (i, heads) in folds.models.iter().enumerate() {
        let part = train
            .iter()
            .copied()
            .filter(|(index, _)| folds.assignment.get(*index) == Some(&i))
            .collect::<Vec<_>>();
        let held = evidence(network, &part, budget, views.calibrated(heads), block)?;
        rows.extend(part.into_iter().map(|(index, _)| index).zip(held));
    }
    // Restore original indices before matching labels or summing
    // gradients. The same indices also seeded the searches above.
    rows.sort_unstable_by_key(|(index, _)| *index);
    if !rows.iter().map(|(i, _)| i).eq(train.iter().map(|(i, _)| i)) {
        return Err("incomplete cross-fitted evidence".into());
    }
    Ok(rows.into_iter().map(|(_, root)| root).collect())
}

#[test]
fn each_row_matches_a_search_with_only_its_training_fold() -> Result<()> {
    let cases = dataset(12, 1817)?;
    let views = Views::default();
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 1294)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let net = decisions::frozen(&agent)?.with_batch_size(8)?;
    let mode = calibration::Fit::Affine;
    let folds = calibration::CrossFit::fit(&net, &cases, views, mode.into(), 3)?;
    let full = calibration::Heads::fit(&net, &cases, views, mode)?;
    let mut train = training_roots(&cases);
    // An uninformative row can leave a gap between search seeds.
    train.remove(1);
    let rows = evidence_for_folds(&net, &train, &folds, 12, views.calibrated(&full), 3)?;
    assert_eq!(rows.len(), train.len());
    for i in 0..3 {
        let subset = cases
            .iter()
            .zip(&folds.assignment)
            .filter(|&(_, &id)| id != i)
            .map(|(row, _)| row.clone())
            .collect::<Vec<_>>();
        let refit = calibration::Heads::fit(&net, &subset, views, mode)?;
        for (row, indexed) in rows.iter().zip(&train) {
            if folds.assignment.get(indexed.0) == Some(&i) {
                let independent = evidence(
                    &net,
                    std::slice::from_ref(indexed),
                    12,
                    views.calibrated(&refit),
                    1,
                )?;
                assert_eq!(independent.first(), Some(row));
            }
        }
    }
    Ok(())
}
