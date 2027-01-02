//! Independently differentiate one recorded batch in f64. This small reference uses the exported coefficient order, ordinary spatial dot products, and one board at a time. It requires no device or autodiff.

use super::*;

const CELLS: usize = 64;
const EPS: f64 = 1e-5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gate {
    sample: usize,
    layer: usize,
    cell: usize,
    channel: usize,
}

#[derive(Default)]
struct Probe {
    flips: Vec<(Gate, Option<f64>)>,
    nearest: Option<(Gate, f64)>,
    limit: usize,
    candidates: Vec<(Gate, f64, f64)>,
}

impl Probe {
    fn derivative(&mut self, gate: Gate, x: f64, upstream: f64) -> bool {
        // A nonzero upstream derivative is necessary for an isolated change of this gate to affect any parameter. Preserve the unfiltered nearest gate separately for old audit records.
        if self.limit > 0
            && x != 0.
            && upstream != 0.
            && (self.candidates.len() < self.limit
                || self
                    .candidates
                    .last()
                    .is_some_and(|(_, a, _)| a.abs() > x.abs()))
        {
            let at = self
                .candidates
                .partition_point(|(_, a, _)| a.abs() <= x.abs());
            self.candidates.insert(at, (gate, x, upstream));
            self.candidates.truncate(self.limit);
        }
        if x != 0. && self.nearest.is_none_or(|(_, old)| x.abs() < old.abs()) {
            self.nearest = Some((gate, x));
        }
        if let Some((_, value)) = self.flips.iter_mut().find(|(g, _)| *g == gate) {
            *value = Some(x);
            x <= 0.
        } else {
            x > 0.
        }
    }
}

struct Pass {
    patches: Vec<f64>,
    before_relu: Vec<f64>,
    channels: usize,
}

// Each patch is ordered like one exported filter, [channel, row, column].
// The inverse operation in the backward pass sums overlapping patches.
fn neighbors(mut visit: impl FnMut(usize, usize, usize)) {
    for center in 0..CELLS {
        for tap in 0..9 {
            let r = center / 8 + tap / 3;
            let c = center % 8 + tap % 3;
            if (1..=8).contains(&r) && (1..=8).contains(&c) {
                visit(center, tap, (r - 1) * 8 + c - 1);
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// All arrays here are internal. The validated configuration fixes the coefficient count and every activation has 64 pixels at its given width.
#[allow(clippy::indexing_slicing)]
impl Pass {
    fn new(x: &[f64], filters: &[f64], skip: Option<&[f64]>) -> Self {
        let channels = x.len() / CELLS;
        let kernel = 9 * channels;
        let mut patches = vec![0.; CELLS * kernel];
        neighbors(|center, tap, source| {
            for c in 0..channels {
                patches[center * kernel + c * 9 + tap] = x[source * channels + c];
            }
        });
        let mut before_relu = Vec::with_capacity(CELLS * (filters.len() / kernel));
        for patch in patches.chunks_exact(kernel) {
            for row in filters.chunks_exact(kernel) {
                let v = dot(row, patch);
                before_relu.push(skip.map_or(v, |s| s[before_relu.len()] + 0.5 * v));
            }
        }
        Self {
            patches,
            before_relu,
            channels,
        }
    }

    fn backward(&self, filters: &[f64], output: &[f64], grad: &mut [f64], stem: bool) -> Vec<f64> {
        let n = self.channels * 9;
        let width = filters.len() / n;
        let mut columns = vec![0.; self.patches.len()];
        for ((slab, patch), deltas) in columns
            .chunks_exact_mut(n)
            .zip(self.patches.chunks_exact(n))
            .zip(output.chunks_exact(width))
        {
            for ((row, original), &d) in grad
                .chunks_exact_mut(n)
                .zip(filters.chunks_exact(n))
                .zip(deltas)
            {
                if d == 0. {
                    continue;
                }
                for (g, x) in row.iter_mut().zip(patch) {
                    *g += d * x;
                }
                if !stem {
                    for (dst, w) in slab.iter_mut().zip(original) {
                        *dst += d * w;
                    }
                }
            }
        }
        if stem {
            return vec![];
        }
        let mut dx = vec![0.; CELLS * self.channels];
        neighbors(|center, tap, source| {
            for c in 0..self.channels {
                dx[source * self.channels + c] += columns[center * n + c * 9 + tap];
            }
        });
        dx
    }
}

struct Reference {
    width: usize,
    filters: Vec<Vec<f64>>,
    derivatives: Vec<Vec<f64>>,
    policy: Vec<f64>,
    value: Vec<f64>,
    actor_grad: Vec<f64>,
    critic_grad: Vec<f64>,
    probe: Probe,
    loss: f64,
}

impl Reference {
    fn new(
        config: ResidualConfig,
        weights: &[f32],
        flips: impl IntoIterator<Item = Gate>,
    ) -> Result<Self> {
        if config != super::config(config.width, config.blocks)
            || weights.len() != config.parameters()?
        {
            return Err("invalid Othello network shape".into());
        }
        let width = config.width;
        let mut remaining = weights.iter().copied().map(f64::from);
        let mut take = |n| remaining.by_ref().take(n).collect::<Vec<_>>();
        let filters = (0..=config.blocks * 2)
            .map(|i| take(9 * width * if i == 0 { 2 } else { width }))
            .collect::<Vec<_>>();
        let policy = take(CELLS * width * SLOTS);
        let value = take(CELLS * width);
        Ok(Self {
            width,
            derivatives: filters.iter().map(|w| vec![0.; w.len()]).collect(),
            filters,
            actor_grad: vec![0.; policy.len()],
            critic_grad: vec![0.; value.len()],
            value,
            policy,
            probe: Probe {
                flips: flips.into_iter().map(|g| (g, None)).collect(),
                ..Probe::default()
            },
            loss: 0.,
        })
    }

    // Index by legal Othello move including pass. The original policy is sparse. All illegal logits have zero derivative.
    #[allow(clippy::indexing_slicing)]
    fn actor(&mut self, x: &[f64], dx: &mut [f64], (position, label): PolicySample<'_, Othello>) {
        let mut scores = [0.; SLOTS];
        let mut target = [0.; SLOTS];
        for &(a, p) in &label.policy {
            target[usize::from(a)] = p;
        }
        let mut peak = f64::NEG_INFINITY;
        for &a in &position.actions {
            let j = usize::from(a);
            let score = x
                .iter()
                .zip(self.policy.as_chunks::<SLOTS>().0)
                .map(|(x, w)| x * w[j])
                .sum();
            scores[j] = score;
            peak = peak.max(score);
        }
        let log_mass = position
            .actions
            .iter()
            .map(|&a| (scores[usize::from(a)] - peak).exp())
            .sum::<f64>()
            .ln();
        for &a in &position.actions {
            let j = usize::from(a);
            let logp = scores[j] - peak - log_mass;
            self.loss -= target[j] * logp;
            let d = logp.exp() - target[j];
            for i in 0..x.len() {
                let index = i * SLOTS + j;
                self.actor_grad[index] += x[i] * d;
                dx[i] += self.policy[index] * d;
            }
        }
    }

    fn critic(&mut self, x: &[f64], dx: &mut [f64], label: f64, weight: f64) {
        let prediction = dot(x, &self.value).tanh();
        let residual = prediction - label;
        self.loss += weight * residual * residual;
        let d = 2. * weight * residual * (1. - prediction * prediction);
        for ((y, w), (g, z)) in dx
            .iter_mut()
            .zip(&self.value)
            .zip(self.critic_grad.iter_mut().zip(x))
        {
            *y += d * w;
            *g += d * z;
        }
    }

    fn sample(
        &mut self,
        sample: usize,
        state: &Othello,
        policy: Option<PolicySample<'_, Othello>>,
        label: Option<(f64, f64)>,
    ) -> Result<()> {
        let mut x = Planes
            .features(state)
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let mut passes = Vec::with_capacity(self.filters.len());
        let mut skip = None;
        for (i, filters) in self.filters.iter().enumerate() {
            let pass = Pass::new(&x, filters, skip.as_deref());
            let output = pass.before_relu.iter().map(|&v| v.max(0.)).collect();
            skip = (i % 2 == 1).then_some(x);
            passes.push(pass);
            x = output;
        }
        let mut dx = vec![0.; x.len()];
        if let Some(pair) = policy {
            self.actor(&x, &mut dx, pair);
        }
        if let Some((y, weight)) = label {
            self.critic(&x, &mut dx, y, weight);
        }
        let mut residual: Option<Vec<f64>> = None;
        let layers = self.filters.iter().zip(&mut self.derivatives);
        for (layer, (pass, (weights, gradient))) in passes.iter().zip(layers).enumerate().rev() {
            for (slot, (d, &x)) in dx.iter_mut().zip(&pass.before_relu).enumerate() {
                if !x.is_finite() {
                    return Err("non-finite preactivation".into());
                }
                let gate = Gate {
                    sample,
                    layer,
                    cell: slot / self.width,
                    channel: slot % self.width,
                };
                if !self.probe.derivative(gate, x, *d) {
                    *d = 0.;
                }
            }
            if layer > 0 && layer % 2 == 0 {
                residual = Some(dx.clone());
                for d in &mut dx {
                    *d *= 0.5;
                }
            }
            dx = pass.backward(weights, &dx, gradient, layer == 0);
            if layer % 2 == 1
                && let Some(skip) = residual.take()
            {
                for (x, d) in dx.iter_mut().zip(skip) {
                    *x += d;
                }
            }
        }
        Ok(())
    }

    fn batch(&mut self, batch: MiniBatch<'_>, weight: Option<f32>) -> Result<()> {
        let root = match (weight, batch.values.is_some()) {
            (Some(_), false) => {
                return Err("a root value weight needs separate value examples".into());
            }
            (Some(w), true) => f64::from(w),
            (None, false) => 1.,
            (None, true) => 0.,
        };
        for (i, &pair) in batch.policy.iter().enumerate() {
            let state = &pair.0.state;
            let y = if root > 0. {
                Some((
                    pair.1.value.ok_or("missing value")?.of(state.to_move()),
                    root,
                ))
            } else {
                None
            };
            self.sample(i, state, Some(pair), y)?;
        }
        if let Some(values) = batch.values {
            for (i, (s, v)) in values.into_iter().enumerate() {
                self.sample(
                    i + batch.policy.len(),
                    s,
                    None,
                    Some((v.of(s.to_move()), 1. - root)),
                )?;
            }
        }
        if self.probe.flips.iter().any(|(_, x)| x.is_none()) {
            return Err("requested gate outside this batch or network".into());
        }
        Ok(())
    }

    fn gradient(&self) -> impl Iterator<Item = f64> + '_ {
        self.derivatives
            .iter()
            .flatten()
            .chain(&self.actor_grad)
            .chain(&self.critic_grad)
            .copied()
    }

    fn compare(&self, name: &str, initial: &[f32], observed: &[f32]) -> Result<()> {
        check(name, observed, initial.len())?;
        let mut largest = 0.;
        let mut worst = 0;
        let mut count = 0;
        let mut bad = 0;
        let mut sum = 0.;
        for (i, ((&w, &next), g)) in initial
            .iter()
            .zip(observed)
            .zip(self.gradient())
            .enumerate()
        {
            let g = g / BATCH as f64;
            // At the first update Adam's bias corrections cancel.
            let prediction = f64::from(w) - RATE * g / (g.abs() + EPS);
            let diff = (prediction - f64::from(next)).abs();
            if !diff.is_finite() {
                return Err("non-finite update".into());
            }
            if diff > largest {
                largest = diff;
                worst = i;
            }
            sum += diff;
            count += 1;
            bad += usize::from(diff > 1e-4);
        }
        if count != initial.len() {
            return Err("missing gradient".into());
        }
        let mean = sum / count as f64;
        println!(
            "first={name} weights={count} max={largest:e} at={worst} mean={mean:e} above_1e-4={bad}"
        );
        Ok(())
    }
}

#[path = "refit/audit.rs"]
mod audit;
pub(in super::super::super::super) use audit::audit_gradient;

#[cfg(test)]
#[path = "refit/gradient_tests.rs"]
mod tests;
