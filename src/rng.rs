//! A seeded pseudo-random generator and the Gumbel distribution.
//!
//! The library carries its own generator, `xoshiro256++` seeded through `splitmix64`, so that a search is reproducible from a seed without a dependency, and so that the stream of numbers does not change when a dependency does.

mod _quantile;
mod _stratified;
pub use _stratified::stratified_open01;

/// The `xoshiro256++` generator of Blackman and Vigna, seeded through `splitmix64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

/// Advances a `splitmix64` state and returns its next output.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mix64(*state)
}

/// The SplitMix64 finalizer is also useful for deterministic, indexed draws.
pub(crate) const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl arbolearn_sampling::RandomBits for Rng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Rng::next_u64(self)
    }
}

// Internal callers have already established that the range is nonempty.
#[inline]
pub(crate) fn index(rng: &mut Rng, n: usize) -> usize {
    debug_assert_ne!(n, 0);
    arbolearn_sampling::index(rng, n).unwrap_or_default()
}

// One pass checks support and picks the first mode. Both random draws and policy queries divide by the same peak before summing.
pub(crate) fn weight_peak(weights: impl Iterator<Item = f64>) -> Option<(usize, f64)> {
    let mut best = (0, 0.);
    for (i, weight) in weights.enumerate() {
        if !weight.is_finite() || weight < 0. {
            return None;
        }
        if weight > best.1 {
            best = (i, weight);
        }
    }
    (best.1 > 0.).then_some(best)
}

/// Reuse the exact same scaled sum for draws and probability queries on immutable rows. The first peak also gives deterministic tie breaking.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WeightScale {
    pub(crate) peak: (usize, f64),
    pub(crate) mass: f64,
    terms: usize,
}

impl WeightScale {
    pub(crate) fn new(weights: impl Iterator<Item = f64> + Clone) -> Option<Self> {
        let peak = weight_peak(weights.clone())?;
        let mut n = 0usize;
        let mass = weights
            .map(|w| {
                n += 1;
                w / peak.1
            })
            .sum::<f64>();
        Some(Self {
            peak,
            mass,
            terms: n,
        })
    }

    pub(crate) fn probability(self, weight: f64) -> f64 {
        (weight / self.peak.1) / self.mass
    }

    // Only draw from the same immutable row that supplied the scale.
    pub(crate) fn draw(
        self,
        weights: impl Iterator<Item = f64> + Clone,
        rng: &mut Rng,
    ) -> Option<(usize, f64)> {
        draw_scaled(weights, self.terms, self.peak.1, self.mass, rng)
            .map(|(i, w)| (i, self.probability(w)))
    }
}

// For rows already checked and summed by the caller. This also covers unit-mass rows normalized once when building a transition table.
#[cfg(any(feature = "search", feature = "rl"))]
pub(crate) fn draw_mass(
    weights: impl ExactSizeIterator<Item = f64> + Clone,
    mass: f64,
    rng: &mut Rng,
) -> Option<(usize, f64)> {
    let terms = weights.len();
    draw_scaled(weights, terms, 1., mass, rng)
}

fn draw_scaled(
    weights: impl Iterator<Item = f64> + Clone,
    terms: usize,
    divisor: f64,
    mass: f64,
    rng: &mut Rng,
) -> Option<(usize, f64)> {
    // Bound the error in both the scaled sum and a partial subtraction. Each chain has at most n+4 rounded operations on magnitudes bounded by the total mass. Allow slack for the midpoint and subnormal weights. If the usual bound k*u/(1-k*u) gets large, skip the approximation.
    let error = 4. * (terms as f64 + 4.) * f64::EPSILON;
    let tolerance = if error < 1. {
        error * mass
    } else {
        f64::INFINITY
    };
    let word = rng.next_u64();
    let mut ticket = midpoint(word) * mass;
    for (i, weight) in weights.clone().enumerate() {
        if weight > 0. {
            ticket -= weight / divisor;
            if ticket <= tolerance {
                if ticket < -tolerance {
                    return Some((i, weight));
                }
                break;
            }
        }
    }
    // Refine the original quantile, including the low bits of its first word. Restarting with an independent ticket would bias the distribution near each boundary.
    _quantile::draw(weights, word, rng)
}

fn midpoint(word: u64) -> f64 {
    // The half step excludes zero, but the last midpoint rounds to 1. Use its nearest interior neighbour without changing other seeded draws.
    let midpoint = ((word >> 11) as f64 + 0.5) * (1.0 / (1_u64 << 53) as f64);
    midpoint.min(1.0 - f64::EPSILON / 2.0)
}

impl Rng {
    /// Creates a generator whose whole stream is determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut state = seed;
        Self {
            s: [
                splitmix64(&mut state),
                splitmix64(&mut state),
                splitmix64(&mut state),
                splitmix64(&mut state),
            ],
        }
    }

    /// The four stream words in generator order. Save all four alongside a paused sampler to resume at its next draw.
    #[must_use]
    pub fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Reconstruct a stream saved by [`Self::state`]. Reject the all-zero state, which cannot produce a nonzero draw.
    #[must_use]
    pub fn from_state(s: [u64; 4]) -> Option<Self> {
        (s != [0; 4]).then_some(Self { s })
    }

    /// Returns the next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let [s0, s1, s2, s3] = self.s;
        let result = s0.wrapping_add(s3).rotate_left(23).wrapping_add(s0);
        let t = s1 << 17;
        let mut s = [s0, s1, s2 ^ s0, s3 ^ s1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        self.s = s;
        result
    }

    /// Samples uniformly from `0..len`. An empty range returns `None` without advancing the stream.
    pub fn index(&mut self, len: usize) -> Option<usize> {
        arbolearn_sampling::index(self, len)
    }

    /// Draws an index in proportion to finite nonnegative weights. Scaling by their maximum avoids overflow. Usually consumes one word. A probability boundary inside the selected interval can require more bits. Returns `None` without drawing for invalid weights or zero total mass.
    pub fn weighted_index(&mut self, weights: impl Iterator<Item = f64> + Clone) -> Option<usize> {
        self.weighted_choice(weights).map(|(i, _)| i)
    }

    pub(crate) fn weighted_choice(
        &mut self,
        weights: impl Iterator<Item = f64> + Clone,
    ) -> Option<(usize, f64)> {
        WeightScale::new(weights.clone())?.draw(weights, self)
    }

    // Compare independent 53-bit blocks to the binary digits of a validated probability. A single open01 comparison can never select the exploration branch below its first midpoint.
    #[cfg(any(feature = "learning", feature = "search", test))]
    pub(crate) fn bernoulli(&mut self, mut probability: f64) -> bool {
        debug_assert!((0.0..=1.0).contains(&probability));
        while probability > 0. && probability < 1. {
            let scaled = probability * (1_u64 << 53) as f64;
            let draw = (self.next_u64() >> 11) as f64;
            if draw != scaled.floor() {
                return draw < scaled;
            }
            probability = scaled.fract();
        }
        probability == 1.
    }

    /// Returns a uniform number in the open interval `(0, 1)`, never zero, so that its logarithm is finite.
    pub fn open01(&mut self) -> f64 {
        midpoint(self.next_u64())
    }

    /// Shuffle a slice in place. Each swap chooses uniformly among the remaining elements.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, index(self, i + 1));
        }
    }

    /// Two independent standard normal draws using the Box-Muller transform.
    pub fn normal_pair(&mut self) -> [f64; 2] {
        let radius = (-2.0 * self.open01().ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.open01()).sin_cos();
        [radius * cos, radius * sin]
    }

    /// Returns a sample of the standard Gumbel distribution, `-ln(-ln(u))` for a uniform `u`.
    pub fn gumbel(&mut self) -> f64 {
        -(-self.open01().ln()).ln()
    }

    /// Fills a batch in exactly the same order as calling [`gumbel`](Self::gumbel) once per slot.
    ///
    /// Separate passes let independent logarithms overlap and need no extra storage.
    pub fn fill_gumbel(&mut self, out: &mut [f64]) {
        for x in out.iter_mut() {
            *x = self.open01();
        }
        for x in out.iter_mut() {
            *x = -x.ln();
        }
        for x in out {
            *x = -x.ln();
        }
    }

    /// Returns a generator with an independent stream, for a child search that must not share draws with its parent.
    pub fn fork(&mut self) -> Self {
        Self::new(self.next_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffles_are_seeded_permutations_and_zero_or_one_item_consumes_nothing() {
        let mut a = Rng::new(8);
        let mut b = a.clone();
        a.shuffle(&mut [0]);
        a.shuffle::<u8>(&mut []);
        assert_eq!(a, b);
        let mut x: Vec<_> = (0..64).collect();
        let mut y = x.clone();
        a.shuffle(&mut x);
        assert_ne!(x, y);
        b.shuffle(&mut y);
        assert_eq!(x, y);
        x.sort_unstable();
        assert!(x.into_iter().eq(0..64));
    }

    #[test]
    fn normal_pairs_are_centered_uncorrelated_and_have_unit_variance() {
        let mut rng = Rng::new(48);
        let mut moments = [0.0; 5];
        for _ in 0..100_000 {
            let [x, y] = rng.normal_pair();
            for (sum, p) in moments
                .iter_mut()
                .zip([x, y, x * x - 1.0, y * y - 1.0, x * y])
            {
                *sum += p / 100_000.0;
            }
        }
        assert!(moments.iter().all(|m| m.abs() < 0.02), "{moments:?}");
    }

    #[test]
    fn splitmix64_matches_the_reference_output() {
        // The first output of splitmix64 from state 0, from the reference implementation of Vigna.
        let mut state = 0;
        assert_eq!(splitmix64(&mut state), 0xe220_a839_7b1d_cdaf);
    }

    #[test]
    fn same_seed_gives_same_stream() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let mut c = Rng::new(8);
        let xs: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
        let ys: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
        let zs: Vec<u64> = (0..16).map(|_| c.next_u64()).collect();
        assert_eq!(xs, ys);
        assert_ne!(xs, zs);
    }

    #[test]
    fn extreme_draws_keep_both_the_uniform_and_gumbel_samples_finite() {
        for word in [0, u64::MAX] {
            // With s[0] zero, rotating either extreme s[3] returns it unchanged.
            let rng = Rng { s: [0, 1, 0, word] };
            assert_eq!(rng.clone().next_u64(), word);
            let u = rng.clone().open01();
            assert!(u > 0.0 && u < 1.0, "word {word} produced {u}");
            assert!(rng.clone().gumbel().is_finite());
        }
    }

    #[test]
    fn batched_gumbels_preserve_each_draw_and_the_tail_of_the_stream() {
        let mut batch = Rng::new(4567);
        let mut scalar = batch.clone();
        for width in [0, 1, 2, 17, 64, 65, 2048] {
            let mut v = vec![0.; width];
            batch.fill_gumbel(&mut v);
            for x in v {
                assert_eq!(x.to_bits(), scalar.gumbel().to_bits());
            }
            assert_eq!(batch, scalar);
        }
    }

    #[test]
    fn exploration_can_resolve_probabilities_below_one_midpoint() {
        let mut rng = Rng::from_state([0, 1, 0, 0]).unwrap();
        let saved = rng.clone();
        assert!(!rng.bernoulli(0.));
        assert!(rng.bernoulli(1.));
        assert_eq!(rng, saved);
        // The first 53 bits are zero. The second draw is below half, so the uniform fraction is strictly smaller than 2^-54.
        let mut expected = saved;
        assert_eq!(expected.next_u64(), 0);
        assert!(expected.next_u64() < 1 << 63);
        assert!(rng.bernoulli(2f64.powi(-54)));
        assert_eq!(rng, expected);
    }

    #[test]
    fn open01_stays_inside_the_open_interval() {
        let mut rng = Rng::new(1);
        for _ in 0..100_000 {
            let u = rng.open01();
            assert!(u > 0.0 && u < 1.0);
        }
    }

    #[test]
    fn gumbel_has_the_euler_mascheroni_mean_and_its_variance() {
        // Rust 1.91 has no constant for this mean. The variance is pi² / 6, so 400,000 samples give a standard error of about 0.002.
        const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;
        let mut rng = Rng::new(42);
        let n = 400_000;
        let xs: Vec<f64> = (0..n).map(|_| rng.gumbel()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!((mean - EULER_MASCHERONI).abs() < 0.01, "mean {mean}");
        assert!(
            (var - std::f64::consts::PI.powi(2) / 6.0).abs() < 0.03,
            "variance {var}"
        );
    }
}
