//! Reuse the classification of the open edges of a frozen path.
//! The last row has an independent bootstrap. Leave all planes intact
//! for compensated scans, numerical recovery and device uploads.

use super::{
    TraceBatch,
    columns::{advance, all, all_finite},
};
use shared::Shape;

mod shared;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
pub(super) enum Uniform {
    Edge(f64),
    Shared {
        weight: Option<f64>,
        discount: Option<f64>,
        shape: Shape,
    },
}

impl TraceBatch {
    pub(super) fn from_planes(lanes: usize, len: usize, stride: usize, data: Vec<f64>) -> Self {
        Self {
            lanes,
            len,
            stride,
            data,
            reversed: false,
            uniform: Default::default(),
        }
    }
}

// Only positive values may stand for an entire plane. This also keeps
// +0 and -0 distinct.
fn repeated(plane: &[f64]) -> Option<f64> {
    let (&x, rest) = plane.split_first()?;
    // Stop at the first mixed block. A vector reduction over the
    // whole plane made a rare early terminal as costly as a full pass.
    (x > 0. && rest.chunks(64).all(|block| all(block, |y| y == x))).then_some(x)
}

impl Uniform {
    pub(super) fn detect(batch: &TraceBatch) -> Option<Self> {
        if batch.lanes == 1 || batch.len == batch.lanes {
            return None;
        }
        let open = if batch.reversed {
            batch.lanes..batch.len
        } else {
            0..batch.len - batch.lanes
        };
        let mut planes = batch.data.chunks_exact(batch.stride);
        let d = planes.nth(1)?.get(open.clone())?;
        match planes.len() {
            0 => Some(Self::Edge(repeated(d)?)),
            2 => {
                let v = planes.next()?.get(open.clone())?;
                let c = planes.next()?.get(open)?;
                let (shape, weight) = Shape::detect(v, d, c);
                if weight.is_none() && matches!(shape, Shape::General) {
                    return None;
                }
                let discount = weight.and_then(|_| repeated(d));
                Some(Self::Shared {
                    weight,
                    discount,
                    shape,
                })
            }
            _ => None,
        }
    }

    pub(super) fn try_write(
        self,
        batch: &TraceBatch,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if super::avx2::has_fma() {
            // SAFETY: Runtime detection covers both AVX2 and FMA.
            return unsafe { self.wide(batch, gamma, lambda, out) };
        }
        self.sweep(batch, gamma, lambda, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn wide(self, batch: &TraceBatch, gamma: f64, lambda: f64, out: &mut [f64]) -> bool {
        self.sweep(batch, gamma, lambda, out)
    }

    #[inline(always)]
    fn sweep(self, batch: &TraceBatch, gamma: f64, lambda: f64, out: &mut [f64]) -> bool {
        if gamma == 0. {
            return false;
        }
        match self {
            Self::Edge(d) => {
                let keep = gamma * d * lambda;
                if keep == 0. {
                    return false;
                }
                let mut rows = out
                    .chunks_exact_mut(batch.lanes)
                    .rev()
                    .zip(batch.backward(batch.data.split_at(batch.len).0));
                let Some((mut later, last)) = rows.next() else {
                    return false;
                };
                later.copy_from_slice(last);
                for (dst, r) in rows {
                    for ((cell, &x), &y) in dst.iter_mut().zip(r).zip(later.iter()) {
                        *cell = keep.mul_add(y, x);
                    }
                    later = dst;
                }
            }
            Self::Shared {
                weight,
                discount,
                shape,
            } => {
                let shape = shape.at(lambda);
                match (weight, discount) {
                    (Some(w), Some(d)) => {
                        dispatch::<true>(batch, gamma, gamma * d, shape, out, |_| lambda * w)
                    }
                    (Some(w), None) => {
                        dispatch::<false>(batch, gamma, 0., shape, out, |_| lambda * w)
                    }
                    (None, _) if matches!(shape, Shape::General) => return false,
                    (None, _) => dispatch::<false>(batch, gamma, 0., shape, out, |c| lambda * c),
                }
            }
        }
        // The running sum always multiplies its continuation. A NaN
        // or infinity propagates back to the first row even through
        // a zero coefficient. Fall back to the normal checked sweep.
        all_finite(out.split_at(batch.lanes).0)
    }
}

#[inline(always)]
fn dispatch<const CONSTANT: bool>(
    batch: &TraceBatch,
    gamma: f64,
    discount: f64,
    shape: Shape,
    out: &mut [f64],
    weight: impl Fn(f64) -> f64,
) {
    match shape {
        Shape::Zero => scan::<CONSTANT>(batch, gamma, discount, out, |r, d, v, c, y| {
            shared::zero(r, d, v, weight(c), y)
        }),
        Shape::Product(_) => scan::<CONSTANT>(batch, gamma, discount, out, |r, d, v, c, y| {
            shared::product(r, d, v, weight(c), y)
        }),
        Shape::General => scan::<CONSTANT>(batch, gamma, discount, out, |r, d, v, c, y| {
            advance::<true, false>(r, d, v, v, weight(c), y)
        }),
    }
}

#[inline(always)]
fn scan<const CONSTANT: bool>(
    batch: &TraceBatch,
    gamma: f64,
    discount: f64,
    out: &mut [f64],
    step: impl Fn(f64, f64, f64, f64, f64) -> f64,
) {
    let [r, d, v, _, c] = batch.planes();
    let b = batch.lanes;
    let mut rows = out
        .chunks_exact_mut(b)
        .rev()
        .zip(batch.backward(r))
        .zip(batch.backward(d))
        .zip(batch.backward(v))
        .zip(batch.backward(c));
    let Some(((((mut later, r), d), v), _)) = rows.next() else {
        return;
    };
    for (((cell, &r), &d), &v) in later.iter_mut().zip(r).zip(d).zip(v) {
        *cell = (gamma * d).mul_add(v, r);
    }
    for ((((dst, r), d), v), c) in rows {
        for (((((cell, &r), &v), &y), &d), &c) in
            dst.iter_mut().zip(r).zip(v).zip(later.iter()).zip(d).zip(c)
        {
            let factor = if CONSTANT { discount } else { gamma * d };
            *cell = step(r, factor, v, c, y);
        }
        later = dst;
    }
}
