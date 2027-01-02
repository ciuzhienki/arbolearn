//! Independent lanes, with separate contiguous vectors for the value and its rounding error.

use super::TraceBatch;
use crate::returns::pair::{Pair, bootstrap, correct, exact, interpolate, prepend};

#[inline(always)]
fn select(condition: bool, a: Pair, b: Pair) -> Pair {
    use std::hint::select_unpredictable;
    Pair {
        high: select_unpredictable(condition, a.high, b.high),
        low: select_unpredictable(condition, a.low, b.low),
    }
}

#[derive(Clone, Copy)]
enum Sweep {
    Edges,
    Bootstrap,
    Interpolate,
    Correct,
    Mixed,
}

struct Row<'a> {
    planes: [&'a [f64]; 5],
    high: &'a [f64],
    low: &'a mut [f64],
    gamma: f64,
    lambda: f64,
}

impl Row<'_> {
    #[inline(always)]
    #[allow(clippy::indexing_slicing)]
    fn write(self, mode: Sweep, dst: &mut [f64]) {
        let Self {
            planes: [r, d, v, q, c],
            high,
            low,
            gamma,
            lambda,
        } = self;
        let b = dst.len();
        let [r, d, v, q, c] = [&r[..b], &d[..b], &v[..b], &q[..b], &c[..b]];
        let high = &high[..b];
        let low = &mut low[..b];
        for (lane, cell) in dst.iter_mut().enumerate() {
            let later = Pair {
                high: high[lane],
                low: low[lane],
            };
            let discount = gamma * d[lane];
            let r = r[lane];
            let weight = lambda * c[lane];
            let q = q[lane];
            let common = || interpolate(later, r, discount, v[lane], weight, false);
            let other = || correct(later, r, discount, v[lane], q, weight, false);
            let new = match mode {
                Sweep::Edges => prepend(r, discount * lambda, later, false),
                Sweep::Bootstrap => {
                    select(discount == 0., exact(r), bootstrap(r, discount, v[lane]))
                }
                Sweep::Interpolate => select(discount == 0., exact(r), common()),
                Sweep::Correct => select(discount == 0., exact(r), other()),
                Sweep::Mixed => {
                    if discount == 0. {
                        exact(r)
                    } else if weight == 0. {
                        bootstrap(r, discount, v[lane])
                    } else {
                        select(v[lane] == q, common(), other())
                    }
                }
            };
            *cell = new.high;
            low[lane] = new.low;
        }
    }
}

impl TraceBatch {
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn wide(&self, gamma: f64, lambda: f64, out: &mut [f64]) {
        if self.only_edges() {
            self.sweep::<true>(gamma, lambda, out);
        } else {
            self.sweep::<false>(gamma, lambda, out);
        }
    }

    // Constructors validated the planes and closed the last row in every lane. Keep the next output row as the high words, including at the final bootstrap.
    #[inline(always)]
    #[allow(clippy::indexing_slicing)]
    fn sweep<const EDGES: bool>(&self, gamma: f64, lambda: f64, out: &mut [f64]) {
        let b = self.lanes;
        let inputs = self.planes();
        let zeros = vec![0.; b];
        let mut next = &zeros[..];
        let mut errors = vec![0.; b];
        for (t, dst) in out.chunks_exact_mut(b).enumerate().rev() {
            let offset = self.start_of(t);
            let plane = |column: usize| &inputs[column][offset..offset + b];
            let (r, d) = (plane(0), plane(1));
            let [v, q, c] = if EDGES {
                [&zeros[..]; 3]
            } else {
                [plane(2), plane(3), plane(4)]
            };

            let row = Row {
                gamma,
                lambda,
                planes: [r, d, v, q, c],
                high: next,
                low: &mut errors,
            };

            // Ignore terminals when classifying a row. A zero trace
            // weight (including underflow) closes Q but keeps V.
            if EDGES {
                row.write(Sweep::Edges, dst);
            } else {
                let mut same = true;
                let mut distinct = true;
                let mut closed = true;
                for i in 0..b {
                    let live = d[i] != 0.;
                    let open = lambda * c[i] != 0.;
                    same &= !live | (open & (v[i] == q[i]));
                    distinct &= !live | (open & (v[i] != q[i]));
                    closed &= !live | !open;
                }
                if closed {
                    row.write(Sweep::Bootstrap, dst);
                } else if same {
                    row.write(Sweep::Interpolate, dst);
                } else if distinct {
                    row.write(Sweep::Correct, dst);
                } else {
                    row.write(Sweep::Mixed, dst);
                }
            }
            next = dst;
        }
    }
}
