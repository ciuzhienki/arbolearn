//! Host snapshots can follow the order of a Bellman backup in memory.
//! Every caller still sees time-major outputs, error indices, and uploads.

use super::TraceBatch;

// Reverse time in each plane. Keep lanes and padding in place.
fn flip(data: &mut [f64], len: usize, lanes: usize, stride: usize) {
    let half = len / lanes / 2 * lanes;
    for plane in data.chunks_exact_mut(stride) {
        let (left, rest) = plane.split_at_mut(half);
        let right = rest.split_at_mut(len - 2 * half).1.split_at_mut(half).0;
        for (a, b) in left
            .chunks_exact_mut(lanes)
            .zip(right.rchunks_exact_mut(lanes))
        {
            a.swap_with_slice(b);
        }
    }
}

impl TraceBatch {
    pub(super) fn for_state_scans(mut self) -> Self {
        // Repeated wide scans on x86 can stream several ascending
        // inputs at once. Leave narrow and one-shot uploads alone.
        if cfg!(target_arch = "x86_64") && self.lanes >= 16 && self.len >= 65_536 {
            self.flip_time();
        }
        self
    }

    pub(super) fn flip_time(&mut self) {
        flip(&mut self.data, self.len, self.lanes, self.stride);
        self.reversed = !self.reversed;
    }

    #[inline]
    pub(super) fn start_of(&self, time: usize) -> usize {
        if self.reversed {
            self.len - (time + 1) * self.lanes
        } else {
            time * self.lanes
        }
    }

    #[inline]
    pub(super) fn backward<'a>(&self, plane: &'a [f64]) -> impl Iterator<Item = &'a [f64]> {
        let mut rows = plane.chunks_exact(self.lanes);
        let front = self.reversed;
        std::iter::from_fn(move || if front { rows.next() } else { rows.next_back() })
    }

    pub(super) fn copy_rewards(&self, output: &mut [f64]) {
        let rewards = self.data.split_at(self.len).0;
        if self.reversed {
            for (dst, src) in output
                .rchunks_exact_mut(self.lanes)
                .zip(self.backward(rewards))
            {
                dst.copy_from_slice(src);
            }
        } else {
            output.copy_from_slice(rewards);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TraceBatch;
    use crate::Error;

    fn bits(values: Vec<f64>) -> Vec<u64> {
        values.into_iter().map(f64::to_bits).collect()
    }

    fn check(lanes: usize, n: usize, stride: usize, data: Vec<f64>) {
        let a = TraceBatch::from_planes(lanes, n, stride, data.clone());
        let mut b = TraceBatch::from_planes(lanes, n, stride, data);
        b.flip_time();
        assert_eq!(bits(a.copy_dense()), bits(b.copy_dense()));
        for (gamma, lambda) in [(0., 1.), (1., 0.), (0.97, 0.85), (1., 1.)] {
            for scan in [TraceBatch::run, TraceBatch::run_compensated] {
                assert_eq!(
                    scan(&a, gamma, lambda).map(bits),
                    scan(&b, gamma, lambda).map(bits)
                );
            }
        }
        assert_eq!(bits(a.into_dense()), bits(b.into_dense()));
    }

    #[test]
    fn physical_order_does_not_change_a_scan_or_a_transfer() {
        for (steps, lanes) in [(1, 17), (11, 3), (30, 8), (257, 17), (512, 128)] {
            let n = steps * lanes;
            let stride = n + 7;
            for count in [2, 4, 5] {
                for uniform in [false, true] {
                    let mut data = Vec::new();
                    for k in 0..count {
                        for i in 0..n {
                            data.push(match k {
                                0 if i % 79 == 4 => -0.,
                                1 if !uniform && i % 13 == 9 => 0.,
                                1 => 0.875,
                                _ if k == count - 1 && i >= n - lanes => 0.,
                                _ if k == count - 1 && !uniform && i % 17 == 3 => 0.,
                                _ if k == count - 1 => 0.75,
                                _ => (i % 97) as f64 / 11. - k as f64,
                            });
                        }
                        data.resize(data.len() + stride - n, f64::NAN);
                    }
                    check(lanes, n, stride, data);
                }
            }
        }
    }

    #[test]
    fn errors_use_the_original_time_and_lane_after_an_internal_cut() {
        for count in [2, 4, 5] {
            let lanes = 19;
            let n = 33 * lanes;
            let mut data = vec![0.; n * count];
            let row = 17 * lanes + 3;
            data[row] = f64::MAX;
            data[row + lanes] = f64::MAX;
            data[n + row] = 1.;
            data[(count - 1) * n + row] = 1.;
            let mut batch = TraceBatch::from_planes(lanes, n, n, data);
            batch.flip_time();
            let error = Error::Numerical { row };
            assert_eq!(batch.run(1., 1.).unwrap_err(), error);
            assert_eq!(batch.run_compensated(1., 1.).unwrap_err(), error);
        }
    }
}
