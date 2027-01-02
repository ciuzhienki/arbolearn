//! Fit the action map on labelled decisions, using the same symmetry views at training time as its caller will use during search.

use super::*;

pub(super) fn train<M>(
    net: &Prediction<M, Planes>,
    cases: &[Case],
    views: Views,
    fit: Fit,
    mut roots: Option<&mut Values>,
) -> Result<(Option<Policy>, usize)> {
    let mut policy = Vec::with_capacity(cases.len());
    let mut moves = Vec::new();
    let mut replies = Vec::new();

    for chunk in cases.chunks(128) {
        let states = chunk.iter().map(|c| &c.root.state).collect::<Vec<_>>();
        let rows = views.predict(net, &states)?;
        if rows.len() != chunk.len() {
            return Err("missing calibration predictions".into());
        }
        for (case, row) in chunk.iter().zip(rows) {
            if row.actions != case.root.actions || row.priors.len() != case.outcomes.len() {
                return Err("inconsistent calibration actions".into());
            }
            if let Some(samples) = roots.as_mut() {
                samples.record(
                    &case.root.state,
                    row.value.of(case.root.state.to_move()),
                    &row.priors,
                    f64::from(case.best),
                )?;
            }
            if !case.informative() {
                continue;
            }
            let labels = case
                .outcomes
                .iter()
                .map(|&(_, value)| f64::from(value == case.best))
                .collect::<Vec<_>>();
            if matches!(fit, Fit::Replies(_)) {
                let mut inputs = replies::Moves::default();
                inputs.record_replies(&case.root.state, &row)?;
                replies.push((inputs, labels));
            } else if matches!(fit, Fit::Board { moves: true, .. } | Fit::WinLoss(_)) {
                let mut inputs = board::Row::default();
                inputs.record(&case.root.state, &row)?;
                moves.push((inputs, labels));
            } else {
                policy.push((LogPolicy::new(&row.priors)?, labels));
            }
        }
    }
    let samples = policy
        .iter()
        .map(|(p, target)| p.example(target))
        .collect::<Vec<_>>();
    let update = if !replies.is_empty() {
        Some(Policy::Replies(board::train(&replies)?))
    } else if !moves.is_empty() {
        Some(Policy::Moves(board::train(&moves)?))
    } else if samples.is_empty() {
        None
    } else {
        Some(Policy::Temperature(PriorUpdate::fit_temperature(
            &samples, 8.,
        )?))
    };

    Ok((update, samples.len() + moves.len() + replies.len()))
}
