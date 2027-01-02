//! Paired mean and standard error across independent evaluation starts.

pub(super) fn estimate(delta: &[f64]) -> (f64, f64) {
    let n = delta.len() as f64;
    let mean = delta.iter().sum::<f64>() / n;
    let se = (delta.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    (mean, se)
}
