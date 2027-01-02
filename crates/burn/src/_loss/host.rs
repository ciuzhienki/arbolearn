//! Scalar objectives shared by Burn and standalone host execution.
use crate::Error;

#[cfg(feature = "cpu-fast")]
#[inline]
pub(crate) fn squared_residual(error: f32) -> (f32, f32) {
    (error * error, 2. * error)
}

pub(crate) fn unit_huber(error: f32) -> (f32, f32) {
    let slope = error.clamp(-1., 1.);
    (slope * (error - 0.5 * slope), slope)
}

/// Replace validated logits with the derivative of a masked categorical
/// loss. The target mass can differ from one, including zero for padding.
pub(crate) fn policy_row(
    logits: &mut [f32],
    target: &[f32],
    illegal: impl Iterator<Item = bool> + Clone,
    scale: f32,
) -> Result<f32, Error> {
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteLoss);
    }
    let peak = logits
        .iter()
        .zip(illegal.clone())
        .filter_map(|(&x, m)| (!m).then_some(x))
        .fold(f32::NEG_INFINITY, f32::max);
    let (mut mass, mut total, mut expected) = (0., 0., 0.);
    for ((v, blocked), &p) in logits.iter_mut().zip(illegal).zip(target) {
        let z = *v - peak;
        if p != 0. {
            if blocked {
                return Err(Error::NonFiniteLoss);
            }
            expected += p * z;
        }
        *v = if blocked { 0. } else { z.exp() };
        total += *v;
        mass += p;
    }
    if total == 0. {
        return Err(Error::NonFiniteLoss);
    }
    for (v, &p) in logits.iter_mut().zip(target) {
        *v = (*v * (mass / total) - p) * scale;
    }
    Ok((mass * total.ln() - expected) * scale)
}
