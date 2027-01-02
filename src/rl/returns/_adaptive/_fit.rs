use super::{Error, Forecast, NonZeroUsize, ReturnPlan, Utility, finite, horizons};
use crate::utility::Continuation;

/// Learn how far to follow a trajectory before bootstrapping. One paired observation consists of forecasts for several depths at the same start and a separate reference for that start. Use a fresh fit when the policy, critic, model, or task changes materially.
///
/// The only input is a resource limit in decisions. Candidates are one step, two, four, and so on, including the exact limit. The fit stores mean errors and the full covariance matrix. It retains no trajectories. A single weight vector minimizes average squared error across players.
///
/// ```
/// use arbolearn::rl::{Step, Transition, returns::ReturnFit};
/// use std::num::NonZeroUsize;
/// let mut fit = ReturnFit::new(NonZeroUsize::new(2).unwrap());
/// let path = [
///     Transition { observation: 0, action: (), info: (), next: Step::new(1, 0.) },
///     Transition { observation: 1, action: (), info: (), next: Step::new(2, 2.) },
/// ];
/// let before = fit.freeze();
/// let sample = before.forecast(&path, 1., |_| 0.)?;
/// assert_eq!(sample.target(), 0.);
/// // A separate evaluation of this start gives 1.0.
/// fit.observe(sample, 1.)?;
/// let after = fit.freeze();
/// assert_eq!(after.weights().collect::<Vec<_>>(), [(1, 0.5), (2, 0.5)]);
/// # Ok::<(), arbolearn::rl::returns::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ReturnFit<R = f64> {
    limit: NonZeroUsize,
    count: u64,
    scale: f64,
    bias: Vec<R>,
    error_sum: Vec<Continuation<R>>,
    covariance: Vec<Vec<f64>>,
    // The covariance includes noise shared by every estimate. Keep the optimization objective in separate units so that noise cannot erase small differences.
    loss_scale: f64,
    // On the simplex a shifted squared error has a linear term in addition to the Gram matrix. Keep the two sums separate. Storing one triangle pays for the extra low word of each product sum.
    linear: Vec<Continuation>,
    gram: Vec<Vec<Continuation>>,
}

impl<R: Utility> ReturnFit<R> {
    /// Start a calibration for paths of up to `limit` decisions.
    pub fn new(limit: NonZeroUsize) -> Self {
        let k = horizons(limit).count();
        Self {
            limit,
            count: 0,
            scale: 0.,
            bias: vec![R::zero(); k],
            error_sum: vec![Continuation::new(R::zero()); k],
            covariance: vec![vec![0.; k]; k],
            loss_scale: 0.,
            linear: vec![Continuation::new(0.); k],
            gram: (1..=k).map(|n| vec![Continuation::new(0.); n]).collect(),
        }
    }

    /// Number of paired references received. Overlapping starts from a single episode need not be independent.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Common scale for all error coordinates. Zero until the first nonzero residual. In reward units, a mean error is `scale * bias` and a covariance is `scale² * covariance`. The latter may overflow even for ordinary finite forecasts, so both stay scaled here.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Mean signed errors (forecast minus reference) in units of [`Self::scale`], in the same order as [`ReturnPlan::weights`].
    pub fn scaled_bias(&self) -> &[R] {
        &self.bias
    }

    /// Population covariance of scaled errors, averaged over player coordinates. The diagonal holds their variances.
    pub fn scaled_covariance(&self) -> &[Vec<f64>] {
        &self.covariance
    }

    /// Consume a saved forecast after the reference arrives. Prefer an exact evaluation or an independent rollout from the same start under the target policy. Using a completion of the forecast's own random path rewards shared noise. A time limit alone gives no reference. A reference for a state-action value must include the same first action.
    ///
    /// # Errors
    ///
    /// A different horizon limit or non-finite reference leaves this fit unchanged.
    pub fn observe(&mut self, sample: Forecast<R>, reference: R) -> Result<(), Error> {
        if sample.limit != self.limit {
            return Err(Error::HorizonMismatch);
        }
        finite(reference)?;
        let mut delta = sample.values;
        let mut scale = self.scale;
        for p in 0..R::PLAYERS {
            scale = scale.max(self.observe_coordinate(&delta, reference.of(p), p));
        }
        self.count = self.count.saturating_add(1);
        if scale == 0. {
            return Ok(());
        }
        let rescale = self.scale / scale;
        self.scale = scale;
        let gain = 1. / self.count as f64;
        for ((mean, total), value) in self
            .bias
            .iter_mut()
            .zip(&mut self.error_sum)
            .zip(&mut delta)
        {
            let error = residual(*value, reference, scale);
            *value = error.plus(Continuation::new(mean.scaled(-rescale))).value();
            // Divide only for the published mean. Reusing a rounded reciprocal in the accumulator can swamp the signal when alternating large references cancel after several starts.
            *total = total.scale(rescale).plus(error);
            *mean = total.value().scaled(gain);
        }
        // Update the centered population moment directly. A single scale keeps every cross term in the same units.
        for (row, &a) in self.covariance.iter_mut().zip(&delta) {
            for (entry, &b) in row.iter_mut().zip(&delta) {
                *entry = (1. - gain) * (*entry * rescale * rescale + gain * dot(a, b));
            }
        }
        Ok(())
    }

    // Subtract the same residual square from every entry **before** accumulation. On the simplex this removes only a constant. Use the closest candidate as the origin so a single bad forecast cannot shift the other entries by its large squared error.
    fn observe_coordinate(&mut self, values: &[R], reference: f64, p: u8) -> f64 {
        let Some(first) = values.first() else {
            return 0.;
        };
        let first = first.of(p);
        let mut origin = first;
        let mut smallest = f64::INFINITY;
        let mut largest = 0f64;
        let mut shared = true;
        for value in values {
            let x = value.of(p);
            let error = (x - reference).abs();
            shared &= x == first;
            if error < smallest {
                smallest = error;
                origin = x;
            }
            largest = largest.max(error);
        }
        let scale = largest.min(f64::MAX);
        if shared {
            return scale;
        }
        let unit = loss_unit(scale, self.count);
        if unit > self.loss_scale {
            let ratio = self.loss_scale / unit;
            for x in self.linear.iter_mut().chain(self.gram.iter_mut().flatten()) {
                // The ratio squared alone can round to zero even when both multiplications of the old moment are finite.
                *x = x.scale(ratio).scale(ratio);
            }
            self.loss_scale = unit;
        }
        // `e_i e_j - base² = d_i d_j + base (d_i + d_j)`. Opposite noisy references may cancel in the linear term. Rounding that term with each outer product first can erase the whole quadratic. Round the common residual once. Its implied origin may differ from the chosen forecast. In particular, if a large reference swallowed that forecast, the difference `d_i` now includes that entire forecast.
        let label = reference / self.loss_scale;
        let base = origin / self.loss_scale - label;
        let center = Continuation::sum(label, base);
        let mut terms = [0.; usize::BITS as usize + 1];
        for ((term, value), linear) in terms.iter_mut().zip(values).zip(&mut self.linear) {
            *term = (value.of(p) / self.loss_scale - center.high) - center.low;
            *linear = linear.plus(Continuation::new(base).scale(*term));
        }
        for (row, &a) in self.gram.iter_mut().zip(&terms) {
            for (cell, &b) in row.iter_mut().zip(&terms) {
                *cell = cell.plus(Continuation::new(a).scale(b));
            }
        }
        scale
    }

    /// Fit nonnegative weights summing to one using the second moment of paired errors. The first plan uses one step. Save a plan before collecting a batch to keep its targets independent of later labels.
    ///
    /// Even one observation can change the plan. With few or noisy references, compare the frozen candidate to the incumbent on separate starts before adopting it. Match the rollout source and cuts used for deployment.
    pub fn freeze(&self) -> ReturnPlan {
        let (best, weights) = solve(&self.gram, &self.linear);
        ReturnPlan {
            limit: self.limit,
            best: horizons(self.limit)
                .nth(best)
                .and_then(NonZeroUsize::new)
                .unwrap_or(NonZeroUsize::MIN),
            weights,
        }
    }
}

// Scaling the largest error to one wastes the upper half of the exponent range. One bad horizon can then make all other squared errors underflow. Use a power of two so ordinary residuals retain their significant bits.
//
// In the count band [2^k, 2^(k+1)) each residual or difference has magnitude at most 2 * 2^(500 - ceil(k/2)). The three products in a cell therefore sum to less than 2^(1004-k) per player and observation. Each band has 2^k observations. With at most 255 players and 64 bands the accumulated magnitude stays below 2^1018, leaving six bits for the solver.
fn loss_unit(peak: f64, previous: u64) -> f64 {
    let band = previous.saturating_add(1).ilog2();
    let shift = band.div_ceil(2) as i32 - 500;
    let unit = (peak * 2f64.powi(shift)).max(f64::MIN_POSITIVE);
    // Round the positive normal up so rescaling the accumulated products cannot introduce a mantissa error between observations.
    let fraction = (1_u64 << 52) - 1;
    f64::from_bits((unit.to_bits() + fraction) & !fraction)
}

// A reference can be much larger than a forecast. Keep the part lost in the subtraction until it can contribute to a later centered mean.
fn residual<R: Utility>(value: R, reference: R, scale: f64) -> Continuation<R> {
    let raw = Continuation::sum(value, reference.scaled(-1.));
    let high = R::from_coordinates(|p| difference(value.of(p), reference.of(p), scale));
    let low = R::from_coordinates(|p| {
        if raw.high.of(p).is_finite() {
            raw.low.of(p) / scale
        } else {
            0.
        }
    });
    Continuation { high, low }
}

// Subtract close rewards before scaling. Opposite extremes may overflow the subtraction, so scale those operands first.
fn difference(x: f64, y: f64, scale: f64) -> f64 {
    let delta = x - y;
    if delta.is_finite() {
        delta / scale
    } else {
        x / scale - y / scale
    }
}

fn dot<R: Utility>(a: R, b: R) -> f64 {
    (0..R::PLAYERS).map(|p| a.of(p) * b.of(p)).sum::<f64>() / f64::from(R::PLAYERS.max(1))
}

// At the work limit revisit one horizon from the previous pair.
// For transfers a and b from a common donor, the decrease is
// 2*(gap*a + other_gap*b) - (h*a² + 2*cross*a*b + k*b²).
// Test the interior solution against the feasible one-dimensional step.
// Dependent forecasts or an infeasible solution keep the ordinary step.
#[allow(clippy::indexing_slicing)] // All indices are from the current simplex.
fn joint_step(
    [from, to]: [usize; 2],
    previous: [usize; 2],
    weights: &[f64],
    gradient: &[f64],
    cell: impl Fn(usize, usize) -> f64,
    h: f64,
    mass: f64,
) -> Option<(usize, f64, f64)> {
    let other = previous.into_iter().find(|&i| i != from && i != to)?;
    let k = cell(from, from) + cell(other, other) - 2. * cell(from, other);
    if k <= 0. {
        return None;
    }
    let cross = cell(to, other) - cell(from, other) + cell(from, from) - cell(to, from);
    let ratio = cross / k;
    let projected = h - cross * ratio;
    if projected <= 0. {
        return None;
    }
    let gap = gradient[from] - gradient[to];
    let other_gap = gradient[from] - gradient[other];
    let a = (gap - ratio * other_gap) / projected;
    let b = (other_gap - cross * a) / k;
    if a + b > weights[from] || a < -weights[to] || b < -weights[other] {
        return None;
    }
    let gain = a * (2. * gap - h * a - cross * b) + b * (2. * other_gap - k * b - cross * a);
    (gain > mass * (2. * gap - mass * h)).then_some((other, a, b))
}

// Coordinate descent on the simplex. Every transfer preserves total mass.
#[allow(clippy::indexing_slicing)] // A nonempty lower triangle, bounded by the number of horizons.
fn solve(gram: &[Vec<Continuation>], linear: &[Continuation]) -> (usize, Vec<f64>) {
    let k = gram.len();
    let diagonal = |i: usize| gram[i][i].plus(linear[i].scale(2.));
    let mut best = 0;
    let mut lowest = diagonal(0);
    for i in 1..k {
        let loss = diagonal(i);
        if (loss.high, loss.low) < (lowest.high, lowest.low) {
            best = i;
            lowest = loss;
        }
    }
    // Different starts can choose different origins. Subtract one common linear coefficient before rounding, so a large offset cannot hide the derivatives on a nearly flat simplex.
    let shift = linear[best].scale(-1.);
    let mut offsets = [0.; usize::BITS as usize + 1];
    for (x, &v) in offsets.iter_mut().zip(linear) {
        *x = v.plus(shift).value();
    }
    let cell = |i: usize, j: usize| gram[i.max(j)][i.min(j)].value();
    let moment = |i: usize, j: usize| cell(i, j) + (offsets[i] + offsets[j]);
    let mut weights = vec![0f64; k];
    let mut risk = moment(best, best);
    // Moving mass from the best horizon to j has derivative 2 * (moment[best][j] - risk). By convexity, nonnegative derivatives certify this horizon before cancellation in another pair can make its loss look even lower.
    if (0..k).all(|j| moment(best, j) >= risk) {
        weights[best] = 1.;
        return (best, weights);
    }
    // Start with the best segment. Two individually noisy forecasts can cancel exactly. Starting at the best vertex can take arbitrarily many alternating updates to find them.
    let mut pair = (best, best, 1., 0.);
    for i in 0..k {
        for j in i + 1..k {
            let cross = moment(i, j);
            let a = moment(j, j) - cross;
            let b = moment(i, i) - cross;
            if a > 0. && b > 0. {
                let (left, right) = (a / (a + b), b / (a + b));
                let squared = left * (left * moment(i, i) + right * cross)
                    + right * (right * moment(j, j) + left * cross);
                if squared < risk {
                    pair = (i, j, left, right);
                    risk = squared;
                }
            }
        }
    }
    let (i, j, left, right) = pair;
    weights[i] = left;
    weights[j] += right;
    // The common offset of the gradient cancels in every transfer.
    let mut gradient: Vec<_> = (0..k)
        .map(|n| left * cell(n, i) + right * cell(n, j) + offsets[n])
        .collect();
    let mut previous = [i, j];
    // Bound work even for ill-conditioned empirical moments.
    for remaining in (0..k * f64::MANTISSA_DIGITS as usize).rev() {
        let mut from = 0;
        let mut to = 0;
        for i in 1..k {
            if weights[i] > 0. && (weights[from] == 0. || gradient[i] > gradient[from]) {
                from = i;
            }
            if gradient[i] < gradient[to] {
                to = i;
            }
        }
        let gap = gradient[from] - gradient[to];
        let curvature = cell(from, from) + cell(to, to) - 2. * cell(from, to);
        if gap <= f64::EPSILON * (gradient[from].abs() + gradient[to].abs()) {
            break;
        }
        let mass = if curvature > 0. {
            weights[from].min(gap / curvature)
        } else {
            weights[from]
        };
        if remaining == 0
            && let Some((other, a, b)) = joint_step(
                [from, to],
                previous,
                &weights,
                &gradient,
                cell,
                curvature,
                mass,
            )
        {
            weights[from] -= a + b;
            weights[to] += a;
            weights[other] += b;
            break;
        }
        previous = [from, to];
        weights[from] -= mass;
        weights[to] += mass;
        for (n, g) in gradient.iter_mut().enumerate() {
            *g += mass * (cell(n, to) - cell(n, from));
        }
    }
    let total = weights.iter().sum::<f64>();
    for w in &mut weights {
        *w /= total;
    }
    (best, weights)
}
