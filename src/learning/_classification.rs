//! Categorical losses from one row of logits, in natural logarithms.

use crate::root::{Error, checked_scale, masked_argmax};

// Leave one maximum out of the sum. Its exponential contributes exactly one, so ln_1p retains the loss even when the other classes have tiny mass.
fn partition(logits: &[f64]) -> Result<(f64, f64), Error> {
    let (peak, best) = masked_argmax(logits, None, None)?;
    let tail = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != peak)
        .map(|(_, &z)| (z - best).exp())
        .sum::<f64>();
    Ok((best, tail.ln_1p()))
}

fn finite(loss: f64) -> Result<f64, Error> {
    loss.is_finite().then_some(loss).ok_or(Error::NonFinite)
}

/// Negative log probability of a zero-based class under softmax.
/// This uses the logit gap directly, even when the probability rounds to zero.
///
/// ```
/// use arbolearn::learning::log_loss;
/// assert_eq!(log_loss(&[1000., -1000.], 1)?, 2000.);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Rejects an empty row, an out-of-range class, and non-finite logits or loss.
pub fn log_loss(logits: &[f64], class: usize) -> Result<f64, Error> {
    let (best, log_sum) = partition(logits)?;
    let score = *logits.get(class).ok_or(Error::Dimensions)?;
    finite((best - score) + log_sum)
}

/// Mean [log loss](log_loss) under nonnegative target weights in class order.
/// Counts and probabilities give each row one vote. A zero target still leaves its class in the softmax. To restrict the possible classes, gather the same legal slots on both sides first.
///
/// For predictions supplied as weights use [`crate::root::policy_loss`].
///
/// # Errors
///
/// Rejects unequal widths, negative targets, zero total target mass, and non-finite inputs or loss.
pub fn cross_entropy(logits: &[f64], target: &[f64]) -> Result<f64, Error> {
    if logits.len() != target.len() {
        return Err(Error::Dimensions);
    }
    let (best, log_sum) = partition(logits)?;
    let labels = checked_scale(target)?;
    gaps(
        logits,
        target.iter().map(|&w| labels.probability(w)),
        best,
        log_sum,
    )
}

// The optimizer already has normalized labels and the partition sum.
pub(super) fn gaps(
    logits: &[f64],
    probabilities: impl Iterator<Item = f64>,
    best: f64,
    log_sum: f64,
) -> Result<f64, Error> {
    let mut loss = log_sum;
    for (&z, p) in logits.iter().zip(probabilities) {
        if p > 0. {
            let gap = best - z;
            loss += if gap.is_finite() {
                p * gap
            } else {
                // Opposite finite extremes can overflow before weighting.
                p * best - p * z
            };
        }
    }
    finite(loss)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Rule, policy_loss};

    #[test]
    fn counts_and_hard_classes_match_the_root_distribution() -> Result<(), Error> {
        let z = [2., -1., 2.];
        let mut p = z;
        Rule::Boltzmann(1.).normalize_scores(&mut p)?;
        let counts = [1., 3., 0.];
        let loss = cross_entropy(&z, &counts)?;
        assert!((loss - policy_loss(&counts, &p)?.cross_entropy).abs() < 1e-14);
        assert_eq!(loss, cross_entropy(&z, &[0.25, 0.75, 0.])?);
        // A common scale leaves both objectives unchanged even if the raw sum overflows.
        let wide = counts.map(|w| w * 2_f64.powi(1022));
        assert_eq!(loss, cross_entropy(&z, &wide)?);
        assert_eq!(policy_loss(&counts, &p)?, policy_loss(&wide, &p)?);
        assert_eq!(log_loss(&z, 1)?, cross_entropy(&z, &[0., 1., 0.])?);
        assert_eq!(log_loss(&[7.], 0)?, 0.);
        Ok(())
    }

    #[test]
    fn binary_margin_and_large_offsets() -> Result<(), Error> {
        let d = 3_f64.ln();
        let expected = -(0.25 * 0.75_f64.ln() + 0.75 * 0.25_f64.ln());
        for row in [[d, 0.], [d / 2., -d / 2.]] {
            assert!((cross_entropy(&row, &[1., 3.])? - expected).abs() < 1e-14);
        }
        assert_eq!(log_loss(&[f64::MAX; 2], 1)?, 2_f64.ln());
        assert_eq!(log_loss(&[40., 0.], 0)?, (-40_f64).exp().ln_1p());
        assert_eq!(cross_entropy(&[1000., -1000.], &[f64::MAX; 2])?, 1000.);
        assert_eq!(cross_entropy(&[f64::MAX, f64::MIN], &[1., 0.])?, 0.);
        assert_eq!(cross_entropy(&[f64::MAX, f64::MIN], &[1., 1.])?, f64::MAX);
        Ok(())
    }

    #[test]
    fn reject_invalid_rows_and_unrepresentable_losses() {
        assert_eq!(log_loss(&[], 0), Err(Error::NoDecision));
        assert_eq!(log_loss(&[1.], 1), Err(Error::Dimensions));
        assert_eq!(log_loss(&[0., f64::NAN], 0), Err(Error::NonFinite));
        assert_eq!(log_loss(&[f64::MAX, f64::MIN], 1), Err(Error::NonFinite));
        assert_eq!(cross_entropy(&[f64::NAN], &[]), Err(Error::Dimensions));
        assert_eq!(cross_entropy(&[f64::NAN], &[0.]), Err(Error::NonFinite));
        assert_eq!(
            cross_entropy(&[1., 0.], &[-1., f64::NAN]),
            Err(Error::NonFinite)
        );
        assert_eq!(cross_entropy(&[1.], &[0.]), Err(Error::NoDecision));
        assert_eq!(cross_entropy(&[1.], &[-1.]), Err(Error::NoDecision));
        assert_eq!(
            cross_entropy(&[1.], &[f64::INFINITY]),
            Err(Error::NonFinite)
        );
    }
}
