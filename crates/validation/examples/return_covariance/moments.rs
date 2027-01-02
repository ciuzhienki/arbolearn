//! Feed moment comparisons to the public solver without sampling more paths.

use super::{DEPTHS, LIMIT, Result};
use arbolearn::{
    rl::returns::{Forecast, ReturnFit, ReturnPlan},
    utility::Backup,
};
use std::num::NonZeroUsize;

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-12 * (1. + a.abs() + b.abs()),
        "{a} vs {b}"
    );
}

pub(super) fn profile(
    plan: &ReturnPlan,
    values: impl IntoIterator<Item = f64>,
) -> Result<Forecast> {
    let mut residuals = DEPTHS.into_iter().zip(values).peekable();
    let steps = (1..=LIMIT).map(|t| {
        let value = residuals
            .next_if(|(depth, _)| *depth == t)
            .map_or(0., |(_, x)| x);
        (Backup::identity(), value)
    });
    Ok(plan.edges(steps)?)
}

pub(super) fn diagonal(fit: &ReturnFit) -> Result<ReturnPlan> {
    let mut independent = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
    let cold = independent.freeze();
    assert!(cold.weights().map(|(n, _)| n).eq(DEPTHS));
    // Two equally weighted rows per coordinate. Only coordinate i differs from its mean, by `±sqrt(K * variance_i)`. This uses the population covariance, with no sample correction or new draws.
    for (i, row) in fit.scaled_covariance().iter().enumerate() {
        let offset = (DEPTHS.len() as f64 * row.get(i).ok_or("missing variance")?).sqrt();
        for shift in [-offset, offset] {
            let values = fit
                .scaled_bias()
                .iter()
                .enumerate()
                .map(|(j, &mean)| mean + if i == j { shift } else { 0. });
            independent.observe(profile(&cold, values)?, 0.)?;
        }
    }
    // Undo only the synthetic fit's normalization. Its inputs were already in the measured fit's common units.
    let scale = independent.scale();
    for (&x, &y) in independent.scaled_bias().iter().zip(fit.scaled_bias()) {
        close(x * scale, y);
    }
    for (i, (a, b)) in independent
        .scaled_covariance()
        .iter()
        .zip(fit.scaled_covariance())
        .enumerate()
    {
        for (j, (&x, &y)) in a.iter().zip(b).enumerate() {
            close(x * scale * scale, if i == j { y } else { 0. });
        }
    }
    Ok(independent.freeze())
}

// Report both plans under the original paired data, including the cross terms that the diagonal fit did not see.
pub(super) fn components(fit: &ReturnFit, plan: &ReturnPlan) -> [f64; 3] {
    let weights = || plan.weights().map(|(_, w)| w);
    let scale = fit.scale();
    let mut bias = 0.;
    let mut diagonal = 0.;
    let mut cross = 0.;
    for (i, ((&mean, row), w)) in fit
        .scaled_bias()
        .iter()
        .zip(fit.scaled_covariance())
        .zip(weights())
        .enumerate()
    {
        bias += mean * w;
        for (j, (&cov, other)) in row.iter().zip(weights()).enumerate() {
            if i == j {
                diagonal += w * other * cov;
            } else {
                cross += w * other * cov;
            }
        }
    }
    [
        bias * scale,
        diagonal * scale * scale,
        cross * scale * scale,
    ]
}
