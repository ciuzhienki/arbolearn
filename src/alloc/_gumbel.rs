//! The improved policy of Gumbel MuZero, `pi' = softmax(logits + sigma(q))`, computed from priors as `prior * exp(sigma(q))`.

mod _packet;
mod _policy;
pub use crate::root::improved_policy;
use crate::root::prior_peak as peak;
pub(crate) use crate::root::scaled_difference;
pub(crate) use _policy::improve_touched;

/// The monotone transform `sigma(q) = (c_visit + max_b N(b)) * c_scale * q` of Danihelka et al. (2022), applied to completed values rescaled to `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sigma {
    /// How fast trust in values grows with visits; `mctx` uses 50.
    pub c_visit: f64,
    /// The strength of trust in values; `mctx` uses 0.1.
    pub c_scale: f64,
}

impl Default for Sigma {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Sigma {
    /// The standard Gumbel MuZero transform shared with device kernels.
    pub const DEFAULT: Self = Self {
        c_visit: 50.0,
        c_scale: 0.1,
    };

    /// Smallest denominator for range normalization, in value units.
    pub const MIN_SPAN: f64 = 1e-8;

    /// The factor that multiplies a rescaled value, given the largest number of completed visits among the edges of the node.
    #[must_use]
    pub fn scale(self, max_visits: u32) -> f64 {
        self.scale_wide(u64::from(max_visits))
    }

    pub(crate) fn scale_wide(self, max_visits: u64) -> f64 {
        (self.c_visit + max_visits as f64) * self.c_scale
    }
}

/// The mixed value of Danihelka et al. (2022): the evaluation of the node blended with the prior-weighted mean of the values of the edges with completed visits, each counted once, the evaluation as one visit.
///
/// `edges` yields `(prior, completed visits, value)`; edges without completed visits are ignored. Returns `evaluation` when no edge with a positive prior has a completed visit.
pub fn mixed_value<I>(evaluation: f64, edges: I) -> f64
where
    I: IntoIterator<Item = (f64, u32, f64)>,
{
    mixed_value_wide(
        evaluation,
        edges.into_iter().map(|(p, n, q)| (p, u64::from(n), q)),
    )
}

pub(crate) fn mixed_value_wide(
    evaluation: f64,
    edges: impl IntoIterator<Item = (f64, u64, f64)>,
) -> f64 {
    let mut mix = Mixture::default();
    for (prior, n, q) in edges {
        mix.add(prior, n, q);
    }
    mix.value(evaluation)
}

pub(crate) use crate::root::Mixture;

/// Rescales `values` in place to `[0, 1]` by their minimum and maximum, with the range floored at `1e-8` as in `mctx`, so that differences of rounding size are not stretched; all-equal values become zeros.
pub fn rescale(values: &mut [f64]) {
    let scale = rescaler(values.iter().copied());
    for v in values.iter_mut() {
        *v = scale.apply(*v);
    }
}

pub(crate) struct Rescaler {
    factor: f64,
    min: f64,
    range: f64,
}

impl Rescaler {
    pub(crate) fn apply(&self, value: f64) -> f64 {
        (self.factor * value - self.min) / self.range
    }
}

pub(crate) struct Extrema {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
}

impl Extrema {
    pub(crate) const EMPTY: Self = Self {
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
    };

    #[inline]
    pub(crate) fn include(self, q: f64) -> Self {
        Self {
            lo: self.lo.min(q),
            hi: self.hi.max(q),
        }
    }

    pub(crate) fn rescaler(self) -> Rescaler {
        // Halve both endpoints before subtraction if their distance overflows.
        let factor = if self.hi - self.lo == f64::INFINITY {
            0.5
        } else {
            1.0
        };
        let min = factor * self.lo;
        let range = (factor * self.hi - min).max(Sigma::MIN_SPAN);
        Rescaler { factor, min, range }
    }
}

pub(crate) fn rescaler(values: impl Iterator<Item = f64>) -> Rescaler {
    values.fold(Extrema::EMPTY, Extrema::include).rescaler()
}

/// An edge that has received a visit in this search, completed or in flight, with its prior, its rescaled completed value, and its count `n`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touched<C = u32> {
    /// The local index of the edge.
    pub edge: usize,
    /// The prior of the edge.
    pub prior: f64,
    /// The rescaled completed value: its own value if it has completed visits, the shared value of unvisited edges otherwise.
    pub q: f64,
    /// Completed plus in-flight visits.
    pub count: C,
}

/// Tracks the improved policy without computing a weight for every edge.
///
/// Untouched edges all take the shared value `q_unvisited`. Supply finite nonnegative priors and their finite sum over all untouched edges as `untouched_mass`. List the untouched edges in decreasing prior order with ties by index. Only the first `k` can receive a unit, so the list can stop there.
///
/// This tracks the same target as [`improved_policy`], [`super::deficits`], and [`super::track`] over every edge. Differences in summation order can break close ties differently. Each path is deterministic. The result in `out` contains `(edge, units)` pairs in increasing edge order.
#[allow(clippy::too_many_arguments)]
pub fn track_improved(
    scratch: &mut super::Waterfill,
    touched: &[Touched],
    untouched: &[(usize, f64)],
    untouched_mass: f64,
    q_unvisited: f64,
    scale: f64,
    k: u32,
    out: &mut Vec<(usize, u32)>,
) {
    _packet::allocate::<true, _>(
        scratch,
        touched,
        untouched,
        untouched_mass,
        q_unvisited,
        scale,
        k,
        out,
    );
}

// The one-unit deficit rule for two arms with completed Q. Keep the order of operations used by `track_improved_wide`, including division before multiplication at the decision boundary. Neither arm has a hidden tail.
#[inline]
pub(crate) fn track_pair(a: Touched<u64>, b: Touched<u64>, scale: f64) -> usize {
    let (mut x, mut y) = (a.prior, b.prior);
    if x > 0.
        && y > 0.
        && a.q != b.q
        && let Some(top) = peak([a.q, b.q].into_iter(), scale)
    {
        x *= top.factor(a.q, scale);
        y *= top.factor(b.q, scale);
    }
    let total = a.count as f64 + b.count as f64 + 1.;
    let z = x + y;
    let left = x / z * total - a.count as f64;
    let right = y / z * total - b.count as f64;
    if left.total_cmp(&right).then(b.edge.cmp(&a.edge)).is_gt() {
        a.edge
    } else {
        b.edge
    }
}

/// Search uses stored single-precision priors and wider visit counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn track_improved_wide(
    scratch: &mut super::Waterfill,
    touched: &[Touched<u64>],
    untouched: &[(usize, f64)],
    untouched_mass: f64,
    q_unvisited: f64,
    scale: f64,
    k: u32,
    out: &mut Vec<(usize, u32)>,
) {
    _packet::allocate::<false, _>(
        scratch,
        touched,
        untouched,
        untouched_mass,
        q_unvisited,
        scale,
        k,
        out,
    );
}

#[cfg(test)]
mod tests;
