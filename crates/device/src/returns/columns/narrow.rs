//! Short fixed-width rows for the time-major trace scan.

use super::TraceColumns;

impl<N> TraceColumns<'_, N> {
    #[inline(always)]
    pub(super) fn narrow<const B: usize>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
    ) {
        if self.behavior.is_some() {
            self.fixed::<B, true, false>(gamma, lambda, out, number);
        } else if self.values.as_ptr() == self.q.as_ptr() {
            self.fixed::<B, false, true>(gamma, lambda, out, number);
        } else {
            self.fixed::<B, false, false>(gamma, lambda, out, number);
        }
    }

    // For a short SIMD row keep the next return in registers. Slicing
    // one row per iteration can cost as much as the backup itself.
    #[allow(clippy::indexing_slicing)]
    #[inline(always)]
    fn fixed<const B: usize, const OFF: bool, const SHARED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
    ) {
        let Some((tail, dst)) = out.as_chunks_mut::<B>().0.split_last_mut() else {
            return;
        };
        let n = self.q.len();
        for j in 0..B {
            let d = gamma * number(&self.discounts[n + j]);
            tail[j] = d.mul_add(number(&self.values[n + j]), number(&self.rewards[n + j]));
        }
        let mut later = *tail;
        let [rs, ds, vs, qs, ps] = [
            self.rewards,
            self.discounts,
            self.values,
            self.q,
            self.target,
        ]
        .map(|x| x.as_chunks::<B>().0);
        let ms = self.behavior.map(|x| x.as_chunks::<B>().0).unwrap_or(ps);
        let rows = dst
            .iter_mut()
            .zip(rs)
            .zip(ds)
            .zip(vs)
            .zip(qs)
            .zip(ps)
            .zip(ms);
        for ((((((dst, r), d), v), q), pi), mu) in rows.rev() {
            for j in 0..B {
                let factor = gamma * number(&d[j]);
                let p = number(&pi[j]);
                let weight = lambda
                    * if OFF {
                        let b = number(&mu[j]);
                        std::hint::select_unpredictable(p >= b, b, p) / b
                    } else {
                        p
                    };
                let value = number(&v[j]);
                let q = if SHARED { value } else { number(&q[j]) };
                later[j] = super::advance::<SHARED, false>(
                    number(&r[j]),
                    factor,
                    value,
                    q,
                    weight,
                    later[j],
                );
            }
            *dst = later;
        }
    }
}
