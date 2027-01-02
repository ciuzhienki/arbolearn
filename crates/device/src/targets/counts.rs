//! Wide visit rows reduce count and weighted payoff together. The policy
//! is optional. Full, value-only and recorded-action reads use the same mean.

use arbolearn::root::{Error, Rule};

#[cfg(target_arch = "x86_64")]
mod avx;

/// One row of search evidence in a caller-defined storage format.
/// Visits determine the policy. When given, the critic provides the
/// payoffs, and every eligible selector still has to be finite.
///
/// ```
/// use arbolearn_device::VisitRow;
/// let row = VisitRow {
///     scores: &[1_f32, 2., f32::NAN],
///     critic: Some(&[0., 1., 0.]),
///     visits: &[1_u16, 3, 4],
///     eligible: Some(&[1_u8, 255, 0]),
/// };
/// let value = row.read_by(|&x| x.into(), |&n| n.into(), |&b| b != 0, None)?;
/// assert_eq!(value, 0.75);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Debug)]
pub struct VisitRow<'a, Score, Count, Mask = bool> {
    pub scores: &'a [Score],
    pub critic: Option<&'a [Score]>,
    pub visits: &'a [Count],
    pub eligible: Option<&'a [Mask]>,
}

impl<Q, N, M> VisitRow<'_, Q, N, M> {
    /// Evaluate [`Rule::Visits`]. Optionally write one probability per slot.
    /// A mask decoder can return a `bool` or a byte. All nonzero bytes
    /// represent legal slots. The decoders must return stable values across repeated reads. Short
    /// or numerically difficult rows are copied to the scalar root rule.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths, non-finite live scores or payoffs, and
    /// rows without eligible visits. Discard the policy on error.
    #[inline(always)]
    pub fn read_by<F: Into<u8>>(
        &self,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        enabled: impl Fn(&M) -> F,
        mut policy: Option<&mut [f64]>,
    ) -> Result<f64, Error> {
        let n = self.scores.len();
        if self.visits.len() != n
            || self.critic.is_some_and(|q| q.len() != n)
            || self.eligible.is_some_and(|m| m.len() != n)
            || policy.as_ref().is_some_and(|p| p.len() != n)
        {
            return Err(Error::Dimensions);
        }
        if let Some(v) = self.reduce(&score, &count, |m| enabled(m).into(), policy.as_deref_mut()) {
            return Ok(v);
        }
        self.retry(score, count, enabled, policy)
    }

    #[cold]
    fn retry<F: Into<u8>>(
        &self,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        enabled: impl Fn(&M) -> F,
        policy: Option<&mut [f64]>,
    ) -> Result<f64, Error> {
        let q = self.scores.iter().map(&score).collect::<Vec<_>>();
        let critic = self
            .critic
            .map(|c| c.iter().map(&score).collect::<Vec<_>>());
        let visits = self.visits.iter().map(count).collect::<Vec<_>>();
        let flags = self
            .eligible
            .map(|m| m.iter().map(|b| enabled(b).into() != 0).collect::<Vec<_>>());
        scalar(&q, critic.as_deref(), &visits, flags.as_deref(), policy)
    }

    #[inline(always)]
    fn reduce(
        &self,
        score: impl Fn(&Q) -> f64,
        visits: impl Fn(&N) -> u32,
        active: impl Fn(&M) -> u8,
        policy: Option<&mut [f64]>,
    ) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        if self.scores.len() >= 8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: This also enables vector conversions in the policy output.
            return unsafe { self.avx(score, visits, active, policy) };
        }
        self.inner(score, visits, active, policy)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn avx(
        &self,
        score: impl Fn(&Q) -> f64,
        visits: impl Fn(&N) -> u32,
        active: impl Fn(&M) -> u8,
        policy: Option<&mut [f64]>,
    ) -> Option<f64> {
        self.inner(score, visits, active, policy)
    }

    #[inline(always)]
    fn inner(
        &self,
        score: impl Fn(&Q) -> f64,
        visits: impl Fn(&N) -> u32,
        active: impl Fn(&M) -> u8,
        policy: Option<&mut [f64]>,
    ) -> Option<f64> {
        let Self {
            scores,
            critic,
            visits: counts,
            eligible: mask,
        } = *self;
        // Keep scalar order for small rows. Above 2^21 the maximum count
        // total no longer fits exactly into the significand of an f64.
        if !(8..=1 << 21).contains(&scores.len()) {
            return None;
        }
        let q = critic.unwrap_or(scores);
        let (blocks, tail) = scores.as_chunks::<8>();
        let (ns, rest) = counts.as_chunks::<8>();
        let (flags, remaining) = mask.map(<[M]>::as_chunks::<8>).unzip();
        let (qs, last) = critic.map(<[Q]>::as_chunks::<8>).unzip();
        // An invalid selector travels in the payoff lane. The mask is applied
        // to the product, so both columns may contain padding at disabled slots.
        let pair = |x: f64, y: f64| std::hint::select_unpredictable(x.is_finite(), y, x);
        let raw = blocks.iter().zip(ns);
        let decode = |x, y, n, m| block(x, y, n, m, &score, &visits, &active);
        // Choose the input layout once per row. Zipping equally long slices
        // keeps the loop free of optional iterator and end-of-column tests.
        let (mass, dot, magnitude) = match (qs, flags) {
            (Some(ys), Some(ms)) => weighted(
                raw.zip(ys)
                    .zip(ms)
                    .map(|(((x, n), y), m)| decode(x, Some(y), n, Some(m))),
            ),
            (Some(ys), None) => {
                weighted(raw.zip(ys).map(|((x, n), y)| decode(x, Some(y), n, None)))
            }
            (None, Some(ms)) => {
                weighted(raw.zip(ms).map(|((x, n), m)| decode(x, None, n, Some(m))))
            }
            (None, None) => weighted(raw.map(|(x, n)| decode(x, None, n, None))),
        };
        let mut count = mass.iter().sum::<f64>();
        let mut value = dot.iter().sum::<f64>();
        let mut norm = magnitude.iter().sum::<f64>();
        for (j, (x, n)) in tail.iter().zip(rest).enumerate() {
            if remaining.is_none_or(|m| m.get(j).is_some_and(|m| active(m) != 0)) {
                let w = f64::from(visits(n));
                let x = last
                    .and_then(|v| v.get(j))
                    .map_or_else(|| score(x), |y| pair(score(x), score(y)));
                count += w;
                let term = w * x;
                value += term;
                norm += term.abs();
            }
        }
        // The numerator bounds the absolute mean since counts are integers.
        if count == 0. || !value.is_finite() || crate::kernel::rank::extreme(norm) {
            return None;
        }
        let cancelled = value.abs() <= norm * ((q.len() as f64 + 32.) * f64::EPSILON);
        value /= count;
        // A tie in the next decision can depend on exact constant payoffs.
        let enabled = |i| mask.is_none_or(|m| m.get(i).is_some_and(|m| active(m) != 0));
        let mut live = q
            .iter()
            .zip(counts)
            .enumerate()
            .filter(|(i, (_, n))| visits(n) != 0 && enabled(*i));
        let first = score(live.next()?.1.0);
        if live.all(|(_, (x, _))| score(x) == first) {
            value = first;
        } else if crate::kernel::rank::tiny(value.abs()) || cancelled {
            return None;
        }
        if let Some(ps) = policy {
            if let Some(ms) = mask {
                for ((p, n), m) in ps.iter_mut().zip(counts).zip(ms) {
                    let w = std::hint::select_unpredictable(active(m) != 0, visits(n), 0);
                    *p = f64::from(w) / count;
                }
            } else {
                for (p, n) in ps.iter_mut().zip(counts) {
                    *p = f64::from(visits(n)) / count;
                }
            }
        }
        Some(value)
    }
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "neon"), inline(always))]
pub(super) fn try_row(
    scores: &[f64],
    critic: Option<&[f64]>,
    counts: &[u32],
    mask: Option<&[bool]>,
    policy: Option<&mut [f64]>,
) -> Option<f64> {
    // On typed slices the selector check vectorizes independently.
    // A visit-weighted read never needs its finite entries again.
    if critic.is_some() {
        let valid = match mask {
            Some(ms) => scores
                .iter()
                .zip(ms)
                .fold(true, |ok, (x, &on)| ok & (!on | x.is_finite())),
            None => scores.iter().fold(true, |ok, x| ok & x.is_finite()),
        };
        if !valid {
            return None;
        }
    }
    VisitRow {
        scores: critic.unwrap_or(scores),
        critic: None,
        visits: counts,
        eligible: mask,
    }
    .reduce(|&x| x, |&n| n, |&m| u8::from(m), policy)
}

#[cold]
pub(super) fn scalar(
    scores: &[f64],
    critic: Option<&[f64]>,
    counts: &[u32],
    mask: Option<&[bool]>,
    policy: Option<&mut [f64]>,
) -> Result<f64, Error> {
    match (policy, critic) {
        (None, _) => Rule::Visits.expected_masked(scores, critic, Some(counts), mask),
        (Some(pi), Some(y)) => Rule::Visits.write_targets_with(scores, y, Some(counts), mask, pi),
        (Some(pi), None) => Rule::Visits.write_targets(scores, Some(counts), mask, pi),
    }
}

pub(super) type Block = ([f64; 8], [u32; 8], [u8; 8]);

// Keep each conversion inside the loop over blocks. Mapping an array of
// references here can leave a separate function call per eight flags.
#[inline(always)]
fn block<Q, N, M>(
    xs: &[Q; 8],
    ys: Option<&[Q; 8]>,
    ns: &[N; 8],
    flags: Option<&[M; 8]>,
    score: &impl Fn(&Q) -> f64,
    visits: &impl Fn(&N) -> u32,
    active: &impl Fn(&M) -> u8,
) -> Block {
    let mut payoffs = [0.; 8];
    let mut counts = [0u32; 8];
    let mut live = [1u8; 8];
    for (dst, x) in payoffs.iter_mut().zip(xs) {
        *dst = score(x);
    }
    if let Some(ys) = ys {
        for (x, y) in payoffs.iter_mut().zip(ys) {
            *x = std::hint::select_unpredictable(x.is_finite(), score(y), *x);
        }
    }
    for (dst, n) in counts.iter_mut().zip(ns) {
        *dst = visits(n);
    }
    if let Some(ms) = flags {
        for (dst, m) in live.iter_mut().zip(ms) {
            *dst = active(m);
        }
    }
    (payoffs, counts, live)
}

#[inline(always)]
fn weighted(blocks: impl ExactSizeIterator<Item = Block>) -> ([f64; 8], [f64; 8], [f64; 8]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if blocks.len() >= 2 {
        return super::neon::weighted(blocks);
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: Detection covers all instructions in the reduction.
        return unsafe { avx::weighted(blocks) };
    }
    let mut mass = [0.; 8];
    let mut dot = [0.; 8];
    let mut magnitude = [0.; 8];
    // Discard disabled slots before summing to prevent NaN padding from
    // changing the reduction order. Keep 0*x for live zero-visit slots so
    // an invalid payoff still sends the row to the ordinary error checks.
    for (xs, ns, mask) in blocks {
        let live = &mask;
        for (((((&x, &n), &on), total), part), norm) in xs
            .iter()
            .zip(&ns)
            .zip(live)
            .zip(&mut mass)
            .zip(&mut dot)
            .zip(&mut magnitude)
        {
            let w = f64::from(n);
            *total += std::hint::select_unpredictable(on != 0, w, 0.);
            let term = std::hint::select_unpredictable(on != 0, w * x, 0.);
            *part += term;
            *norm += term.abs();
        }
    }
    (mass, dot, magnitude)
}
