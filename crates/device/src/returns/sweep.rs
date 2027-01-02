//! Split a reverse pass across independent lanes. Retry failed checks in time order.

use crate::workers::Workers;

pub(super) trait Sweep<const W: usize>: Sync {
    const EXTRA_STRIPS: bool = false;

    // Return false for any invalid input or nonfinite result in this
    // strip. The caller retries in time order before exposing any rows.
    fn sweep<'a>(
        &self,
        offset: usize,
        later: &'a [[f64; W]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; W]]> + DoubleEndedIterator,
    ) -> bool;

    // The caller has checked the time-major layout. Bounds hold for one extra row of bootstrap values as dimensions() reserves space for five planes per element.
    fn run(&self, n: usize, lanes: usize, workers: usize) -> Option<Vec<f64>> {
        let mut out = vec![[0.; W]; n + lanes];
        let (dst, tail) = out.split_at_mut(n);
        // Keep each physical lane together and give each worker a disjoint horizontal strip of every time step. Traces never cross a worker boundary.
        let chunk = if cfg!(feature = "pool") { 2048 } else { 32768 };
        let limit = workers.min(lanes / 8).min(n / chunk).max(1);
        let valid = if limit == 1 {
            self.sweep(0, tail, dst.chunks_exact_mut(lanes))
        } else {
            let pool = Workers::new(limit);
            // Action corrections read two large tables and their cost
            // varies with the sampled slots. Keep spare strips for workers
            // that finish early. Vector state scans favor longer rows.
            let strips = if Self::EXTRA_STRIPS && n >= 32768 && lanes / pool.limit >= 32 {
                pool.limit * 2
            } else {
                pool.limit
            };
            let mut jobs = split(lanes, strips, dst, tail);
            pool.each(jobs.iter_mut(), |(start, suffix, rows, ok)| {
                *ok = self.sweep(*start, suffix, rows.drain(..));
            });
            jobs.iter().all(|job| job.3)
        };
        out.truncate(n);
        valid.then(|| out.into_flattened())
    }
}

type Piece<'a, T> = (usize, &'a mut [T], Vec<&'a mut [T]>, bool);

// Used for f64 and one- or two-player arrays of f64. Callers limit
// the strip count to at most one per eight lanes. The first and last
// strips absorb a misaligned start without padding the resulting array.
pub(super) fn split<'a, T>(
    lanes: usize,
    limit: usize,
    dest: &'a mut [T],
    extra: &'a mut [T],
) -> Vec<Piece<'a, T>> {
    let n = dest.len();
    // Adjacent workers writing different parts of the same cache line
    // have to exchange it at every step. When rows have a fixed
    // alignment, round each interior boundary to a line in the actual
    // output allocation. Avoid introducing odd widths into SIMD loops.
    let line = 64 / size_of::<T>();
    let offset = (dest.as_ptr() as usize / size_of::<T>()) % line;
    let offset = if lanes.is_multiple_of(line) && (offset * size_of::<T>()).is_multiple_of(16) {
        offset
    } else {
        0
    };
    let boundary = |k: usize| {
        if k == 0 {
            0
        } else if k == limit {
            lanes
        } else {
            let width = lanes.div_ceil(limit).next_multiple_of(line);
            if !lanes.is_multiple_of(line) && width <= (lanes - 1) / (limit - 1) {
                return k * width;
            }
            let target = (lanes / limit) * k + k.min(lanes % limit);
            ((target + offset + line / 2) / line) * line - offset
        }
    };
    let mut jobs = Vec::with_capacity(limit);
    let mut tail = extra;
    for k in 0..limit {
        let start = boundary(k);
        let (later, rest) = tail.split_at_mut(boundary(k + 1) - start);
        jobs.push((start, later, Vec::with_capacity(n / lanes), false));
        tail = rest;
    }
    for row in dest.chunks_exact_mut(lanes) {
        let mut cells = row;
        for (_, later, pieces, _) in &mut jobs {
            let (part, rest) = cells.split_at_mut(later.len());
            pieces.push(part);
            cells = rest;
        }
    }
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_slices_partition_every_offset_and_keep_mutable_borrows_disjoint() {
        for lanes in [16, 17, 24, 25, 31, 32, 33, 63, 64, 65, 66, 127, 128, 129] {
            for limit in 2..=lanes / 8 {
                for offset in 0..8 {
                    check::<1>(lanes, limit, offset);
                    check::<2>(lanes, limit, offset);
                }
            }
        }
    }

    fn check<const W: usize>(lanes: usize, limit: usize, offset: usize) {
        let steps = 7;
        let mut storage = vec![[0usize; W]; (steps + 1) * lanes + offset];
        let (padding, matrix) = storage.split_at_mut(offset);
        let (dest, extra) = matrix.split_at_mut(steps * lanes);
        let mut jobs = split(lanes, limit, dest, extra);
        let mut live = Vec::new();
        for (start, tail, strips, _) in jobs.iter_mut().rev() {
            assert_eq!(strips.len(), steps);
            for (t, row) in strips.drain(..).enumerate().rev() {
                assert_eq!(row.len(), tail.len());
                live.push((t * lanes + *start, row));
            }
            live.push((steps * lanes + *start, &mut **tail));
        }
        // Hold all rows at once, then write them in a different order.
        for (base, row) in live.into_iter().rev() {
            for (i, x) in row.iter_mut().enumerate() {
                assert_eq!(*x, [0; W]);
                *x = [base + i + 1; W];
            }
        }
        for (i, x) in matrix.iter().enumerate() {
            assert_eq!(*x, [i + 1; W]);
        }
        assert!(padding.iter().all(|x| *x == [0; W]));
    }
}
