//! Give the ordinary reverse sweep fixed row lengths when it cannot
//! fill a vector. Keep the lane count constant across time, including
//! on the row following a reset. No change to the backup arithmetic.

use super::{Strip, VTraceColumns};

impl<N, F> VTraceColumns<'_, N, F> {
    pub(super) fn short<const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        // Only centered errors can discard the two predictions before the
        // suffix is known. Absolute targets can require re-centering at Q.
        if CENTERED && out.len() >= 1024 && crate::returns::avx2::has_fma() {
            // SAFETY: The processor supports both features. The input
            // lengths have been checked before selecting this path.
            return unsafe { self.time_tiles(gamma, lambda, out, number, flag) };
        }
        match self.lanes {
            1 => self.fixed::<1, CENTERED>(gamma, lambda, out, number, flag),
            2 => self.fixed::<2, CENTERED>(gamma, lambda, out, number, flag),
            3 => self.fixed::<3, CENTERED>(gamma, lambda, out, number, flag),
            _ => false,
        }
    }

    #[inline(always)]
    fn fixed<const B: usize, const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let rows = out
            .as_chunks_mut::<B>()
            .0
            .iter_mut()
            .enumerate()
            .rev()
            .map(|(i, row)| (i * B, row.as_mut_slice()));
        let output = Strip {
            later: &mut [0.; B],
            rows,
        };
        self.dispatch::<CENTERED, false>(gamma, lambda, output, number, flag)
    }
}

#[cfg(target_arch = "x86_64")]
impl<N, F> VTraceColumns<'_, N, F> {
    // Across time only the final multiply and add need a previous
    // result. Compute all other terms four at a time. A 6 KiB tile
    // holds whole vectors and whole rows for all three widths.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::indexing_slicing)]
    fn time_tiles(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        const TILE: usize = 768;
        let b = self.lanes;
        // Keep the final row with its special bootstrap and at most
        // three preceding rows in the ordinary reverse sweep.
        let n = (out.len() - b) / (4 * b) * (4 * b);
        let (prefix, last) = out.split_at_mut(n);
        let rows = last
            .chunks_exact_mut(b)
            .enumerate()
            .rev()
            .map(|(i, row)| (n + i * b, row));
        let mut head = [0.; 3];
        let tail = Strip {
            later: &mut head[..b],
            rows,
        };
        if !self.sweep::<true, false>(gamma, lambda, tail, number, flag) {
            return false;
        }
        head[..b].copy_from_slice(&last[..b]);
        let mut factors = [0.; TILE];
        for (j, part) in prefix.chunks_mut(TILE).enumerate().rev() {
            let keep = &mut factors[..part.len()];
            let tile = Strip {
                later: &mut *keep,
                rows: std::iter::once((j * TILE, &mut *part)),
            };
            if !self.four::<true, true>(gamma, lambda, tile, number, flag) {
                return false;
            }
            let valid = match b {
                1 => fold::<1>(part, keep, &mut head),
                2 => fold::<2>(part, keep, &mut head),
                3 => fold::<3>(part, keep, &mut head),
                _ => return false,
            };
            if !valid {
                return false;
            }
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::indexing_slicing)]
fn fold<const B: usize>(part: &mut [f64], factors: &[f64], head: &mut [f64; 3]) -> bool {
    let mut valid = true;
    let mut next: [f64; B] = std::array::from_fn(|i| head[i]);
    let rows = part
        .as_chunks_mut::<B>()
        .0
        .iter_mut()
        .zip(factors.as_chunks::<B>().0);
    for (row, k) in rows.rev() {
        for i in 0..B {
            next[i] = k[i].mul_add(next[i], row[i]);
            valid &= next[i].is_finite();
        }
        *row = next;
    }
    head[..B].copy_from_slice(&next);
    valid
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[allow(clippy::indexing_slicing)]
    fn compare<const B: usize, const CENTERED: bool>(steps: usize) {
        let n = steps * B;
        let data = |k: usize| {
            (0..n)
                .map(|i| ((k * i + i / 13) % 57) as f64 / 57.)
                .collect::<Vec<_>>()
        };
        let mut r = data(13);
        let mut v = data(17);
        let mut d = data(39);
        let mut next = data(5);
        let p = data(31);
        let mu = vec![0.5; n];
        let cut = (0..n).map(|i| i % 23 == 0).collect::<Vec<_>>();
        for i in (0..n - B).step_by(29) {
            d[i] = -0.;
            r[i] = -0.;
            next[i] = f64::NAN;
            v[i + B] = 1e16;
        }
        for i in (1..n - B).step_by(29) {
            r[i] = 1.;
            d[i] = 1.;
            v[i] = 1e16;
            next[i] = 1e16;
            v[i + B] = next[i];
        }
        for off in [false, true] {
            for cuts in [None, Some(cut.as_slice())] {
                let path = VTraceColumns {
                    lanes: B,
                    rewards: &r,
                    values: &v,
                    discounts: &d,
                    next_values: &next,
                    cuts,
                    target: off.then_some(p.as_slice()),
                    behavior: off.then_some(mu.as_slice()),
                };
                for (gamma, lambda) in [(1., 1.), (0., 0.9), (0.9, -0.), (0.97, 0.85)] {
                    let mut fast = vec![f64::NAN; n];
                    let mut scalar = fast.clone();
                    let number = |x: &f64| *x;
                    let flag = |x: &bool| *x;
                    let rows = scalar
                        .chunks_exact_mut(path.lanes)
                        .enumerate()
                        .rev()
                        .map(|(i, row)| (i * path.lanes, row));
                    let strip = Strip {
                        later: &mut [0.; B],
                        rows,
                    };
                    assert!(path.sweep::<CENTERED, false>(gamma, lambda, strip, number, flag));
                    assert!(path.short::<CENTERED>(gamma, lambda, &mut fast, &number, &flag));
                    if !CENTERED {
                        // A direct closed edge returns its signed reward. A
                        // prepared affine edge may instead add a zero tail.
                        // Check numeric equality across representations and
                        // the exact sign against the ordinary sweep below.
                        let prepared = path.prepare().and_then(|batch| batch.run(gamma, lambda));
                        assert!(prepared.is_ok());
                        for (i, (a, b)) in prepared.iter().flatten().zip(&fast).enumerate() {
                            assert_eq!(a, b, "prepared vs direct, lane count {B}, index {i}");
                        }
                    }
                    for (i, (a, b)) in scalar.into_iter().zip(fast).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "lane count {B}, index {i}, expected {a}, got {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn short_state_and_advantage_scans_preserve_every_bit() {
        for steps in 1792..1796 {
            compare::<1, false>(steps);
            compare::<1, true>(steps);
            compare::<2, false>(steps);
            compare::<2, true>(steps);
            compare::<3, false>(steps);
            compare::<3, true>(steps);
        }
    }
}
