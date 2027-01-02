//! Dense columns shared by host batches and streamed CUDA uploads.

use super::{Error, TraceColumns, clipped, copy_checked, probability, same_prediction, unit};

impl<N> TraceColumns<'_, N> {
    // The caller picks the allocation. Both regular vectors and pinned transfer buffers receive the same compact planes and padding.
    pub(crate) fn pack<B: From<Vec<f64>>>(
        self,
        number: impl Fn(&N) -> f64 + Copy,
        stride: usize,
        reserve: impl FnOnce(usize) -> B,
        writable: impl FnOnce(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<(B, usize), Error> {
        let planes = self.plane_count(number)?;
        let mut storage = reserve(planes * stride);
        let data = writable(&mut storage)?;
        if data.len() != planes * stride {
            return Err(Error::Dimensions);
        }
        let mut valid = true;
        for (i, plane) in data.chunks_exact_mut(stride).enumerate() {
            valid &= self.write_plane(i, planes, plane, number)?;
        }
        if valid {
            Ok((storage, stride))
        } else {
            // Non-finite entries on closed edges may be legal. Release the speculative allocation before constructing the cleaned batch.
            drop(storage);
            self.masked(number).map(|batch| {
                let n = batch.len;
                (batch.into_dense().into(), n)
            })
        }
    }

    pub(crate) fn plane_count(&self, number: impl Fn(&N) -> f64) -> Result<usize, Error> {
        self.shape()?;
        let shared = self.values.as_ptr() == self.q.as_ptr()
            || self
                .values
                .iter()
                .zip(self.q)
                .zip(self.target)
                .all(|((v, q), p)| same_prediction(number(v), number(q), number(p)));
        Ok(if shared { 4 } else { 5 })
    }

    // Called after `plane_count` has verified all lengths. A `false` result requests a row-wise check because a closed branch can have invalid padding.
    pub(crate) fn write_plane(
        &self,
        index: usize,
        planes: usize,
        dest: &mut [f64],
        number: impl Fn(&N) -> f64,
    ) -> Result<bool, Error> {
        // Four lanes sustain higher throughput for the checked copies.
        // The ratio plane also divides, which benefits from a wider loop.
        if self.behavior.is_some() && index + 1 == planes {
            self.pack_plane::<8>(index, planes, dest, number)
        } else {
            self.pack_plane::<4>(index, planes, dest, number)
        }
    }

    fn source(&self, index: usize, planes: usize) -> Result<(&[N], bool), Error> {
        let weights = index + 1 == planes;
        let source = if weights {
            self.target
        } else {
            match index {
                0 => self.rewards,
                1 => self.discounts,
                2 => self.values,
                3 => self.q,
                _ => return Err(Error::Dimensions),
            }
        };
        Ok((source, weights))
    }

    fn pack_plane<const WIDTH: usize>(
        &self,
        index: usize,
        planes: usize,
        dest: &mut [f64],
        number: impl Fn(&N) -> f64,
    ) -> Result<bool, Error> {
        let (source, weights) = self.source(index, planes)?;
        let (entries, padding) = dest
            .split_at_mut_checked(source.len())
            .ok_or(Error::Dimensions)?;
        padding.fill(0.);
        let ratio = self.behavior.filter(|_| weights);
        let bounded = weights || index == 1;
        #[cfg(target_arch = "x86_64")]
        if entries.len() >= 256 {
            use crate::returns::{avx2, avx512};
            if WIDTH >= 8 && avx512::available() {
                // SAFETY: AVX-512F and DQ are available. Both loops zip complete chunks from slices of the same checked length.
                return Ok(unsafe {
                    match ratio {
                        Some(mu) => avx512::retrace(entries, source, mu, &number),
                        None if bounded => avx512::copy::<_, true>(entries, source, &number),
                        None => avx512::copy::<_, false>(entries, source, &number),
                    }
                });
            }
            if WIDTH >= 4 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is available and both inputs use checked slices.
                return Ok(unsafe {
                    match ratio {
                        Some(mu) => avx2::retrace(entries, source, mu, &number),
                        None if bounded => avx2::copy::<_, true>(entries, source, &number),
                        None => avx2::copy::<_, false>(entries, source, &number),
                    }
                });
            }
        }
        if let Some(mu) = ratio {
            let mut good = true;
            for ((dst, p), b) in entries.iter_mut().zip(source).zip(mu) {
                let (p, b) = (number(p), number(b));
                good &= unit(p) & probability(b);
                *dst = clipped(p, b);
            }
            Ok(good)
        } else if bounded {
            Ok(copy_checked(entries, source, number, unit))
        } else {
            Ok(copy_checked(entries, source, number, f64::is_finite))
        }
    }
}

#[cfg(test)]
mod tests;
