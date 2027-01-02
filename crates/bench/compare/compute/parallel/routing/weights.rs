//! Generate an assignment before model calls. No policy rule sees the return law.

/// Group the slots in candidate order. Equal proposed coordinates keep distinct indices.
pub fn assignment(n: usize, slots: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut counts = vec![0; n];
    for slot in slots {
        counts[slot] += 1;
    }
    counts
}

/// Use one common weight scale across independent batches at a fixed rate and width.
/// The individual terms depend only on the assigned observations.
pub fn product(values: &[f64], rate: f64, m: usize) -> f64 {
    assert!(rate > 0. && rate < 2. * m as f64);
    let slope = rate / m as f64;
    values
        .iter()
        .map(|&v| {
            assert!((0.0..=1.0).contains(&v));
            1. + slope * (v - 0.5)
        })
        .product()
}

/// Elementary symmetric means in descending order to preserve the previous prefix.
fn symmetric(values: &[f64], rate: f64) -> f64 {
    let mut coefficients = vec![0.; values.len() + 1];
    coefficients[0] = 1.;
    for (i, &value) in values.iter().enumerate() {
        let n = i + 1;
        for k in (1..=n).rev() {
            coefficients[k] = ((n - k) as f64 * coefficients[k]
                + value * k as f64 * coefficients[k - 1])
                / n as f64;
        }
    }
    let mut factor = 1.;
    let mut total = 1.;
    for (k, &mean) in coefficients.iter().enumerate().skip(1) {
        factor *= rate / k as f64;
        total += factor * mean;
    }
    total
}

/// Shortcuts use the observed numbers alone. A constant sample can come from any law.
fn series(values: &[f64], rate: f64) -> f64 {
    let m = values.len();
    let same = values.iter().all(|&x| x == values[0]);
    let ones = values.iter().filter(|&&x| x == 1.).count();
    if !same && !values.iter().all(|&x| x == 0. || x == 1.) {
        return symmetric(values, rate);
    }
    let mut sum = 1.;
    let mut term = 1.;
    for j in 0..if same { m } else { ones } {
        let next = if same {
            values[0]
        } else {
            (ones - j) as f64 / (m - j) as f64
        };
        term *= rate * next / (j + 1) as f64;
        sum += term;
    }
    sum
}

/// Matched controls see exactly m observations. Scaling cancels in every policy.
pub fn controls(values: &[f64], rate: f64) -> [f64; 3] {
    let m = values.len();
    let fixed = product(values, rate, m);
    let avg = values.iter().sum::<f64>() / m as f64;
    [
        (rate * (avg - 0.5)).exp(),
        fixed,
        series(values, rate) * (-rate / 2.).exp(),
    ]
}

#[derive(Clone, Copy, Default)]
pub struct Sum {
    z: f64,
    x: f64,
    square: f64,
}

impl Sum {
    pub fn add(&mut self, weight: f64, score: f64) {
        assert!(weight.is_finite() && weight > 0.);
        self.z += weight;
        self.x += weight * score;
        self.square += weight * weight;
    }

    pub fn finish(&self, n: usize, only: f64) -> [f64; 3] {
        let z = self.z / n as f64;
        if n == 1 {
            [only, 1., z]
        } else {
            [self.x / self.z, self.z * self.z / self.square, z]
        }
    }
}
