//! A state transition per SIMD lane. Keep the scalar interpolation
//! order and validate only the bootstraps a transition consumes.

use super::VTraceColumns;
use std::arch::x86_64::*;

use crate::returns::avx2::{clipped, finite, load, reset, store, unit};

impl<N, F> VTraceColumns<'_, N, F> {
    // The final partial group and the last step use the portable loop.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::indexing_slicing)]
    pub(super) fn blocks<const OFF: bool, const CUT: bool>(
        &self,
        [r, d, next]: [&mut [f64]; 3],
        same: bool,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let groups = (self.rewards.len() - self.lanes).min(r.len()) / 4;
        let (r, d, next) = (
            r.as_chunks_mut::<4>().0,
            d.as_chunks_mut::<4>().0,
            next.as_chunks_mut::<4>().0,
        );
        let rewards = self.rewards.as_chunks::<4>().0;
        let discounts = self.discounts.as_chunks::<4>().0;
        let values = self.values.as_chunks::<4>().0;
        let baseline = self.values[self.lanes..].as_chunks::<4>().0;
        let following = self.next_values.as_chunks::<4>().0;
        let target = self.target.unwrap_or_default().as_chunks::<4>().0;
        let behavior = self.behavior.unwrap_or_default().as_chunks::<4>().0;
        let flags = self.cuts.unwrap_or_default().as_chunks::<4>().0;
        let zero = _mm256_setzero_pd();
        let mut good = _mm256_cmp_pd::<_CMP_EQ_OQ>(zero, zero);
        for i in 0..groups {
            let x = load(&rewards[i], number);
            let v = load(&values[i], number);
            let discount = load(&discounts[i], number);
            good = _mm256_and_pd(good, _mm256_and_pd(finite(x), finite(v)));
            good = _mm256_and_pd(good, unit(discount));
            let (reward, effective) = if OFF {
                let p = load(&target[i], number);
                let mu = load(&behavior[i], number);
                let rho = clipped(p, mu, &mut good);
                let mixed = crate::returns::avx2::mixture(x, v, rho);
                good = _mm256_and_pd(good, finite(mixed));
                (mixed, _mm256_mul_pd(rho, discount))
            } else {
                (x, discount)
            };

            let live = _mm256_cmp_pd::<_CMP_NEQ_OQ>(effective, zero);
            let child = _mm256_and_pd(live, load(&following[i], number));
            good = _mm256_and_pd(good, finite(child));
            let open = if CUT {
                _mm256_andnot_pd(reset(&flags[i], flag), live)
            } else {
                live
            };
            if !same {
                let expected = load(&baseline[i], number);
                let eq =
                    _mm256_cmpeq_epi64(_mm256_castpd_si256(child), _mm256_castpd_si256(expected));
                good = _mm256_andnot_pd(_mm256_andnot_pd(_mm256_castsi256_pd(eq), open), good);
            }
            let negate = _mm256_andnot_pd(open, _mm256_set1_pd(-0.));
            store(&mut r[i], reward);
            store(&mut d[i], _mm256_xor_pd(effective, negate));
            store(&mut next[i], child);
        }
        _mm256_movemask_pd(good) == 15
    }
}
