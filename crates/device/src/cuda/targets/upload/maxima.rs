//! Fuse the first stage of a maximum reduction into host input validation.
//! Keep the first original slot per lane only when the payoff comes from another table.

use super::{Column, CudaRootValues, Error, RootStaging, RootUpload, Support, dimensions};

#[cfg(target_arch = "x86_64")]
mod wide;

// The fallback transfers one maximum per warp lane.
const LANES: usize = 32;

impl RootStaging {
    /// Compute just the largest eligible value per row. During the required
    /// validation pass, keep at most one partial maximum per CUDA lane. Transfer no
    /// indices or policy. This applies to the greedy value of one score table,
    /// including ties. Use [`Self::masked_argmax`] for a separate critic.
    ///
    /// Each input cell is read once. Release any locks on foreign buffers
    /// before calling [`CudaRootValues::read`].
    ///
    /// # Errors
    ///
    /// Requires a CUDA device, equal nonempty rectangular scores and mask,
    /// and at least one eligible action per row. Eligible scores must be finite.
    pub fn masked_maxima<Q, M>(
        &self,
        actions: usize,
        scores: &[Q],
        mask: &[M],
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<CudaRootValues, Error> {
        Input {
            actions,
            scores,
            critic: scores,
            mask,
        }
        .submit::<false>(self, read, enabled)
    }

    /// Evaluate the first eligible maximum of `scores` using `critic`.
    /// Ties are resolved by original column, including ties across warps.
    /// Use [`Self::masked_pair`] instead for a policy that shares mass
    /// among tied actions. Every input cell is read once on success.
    ///
    /// # Errors
    ///
    /// As for [`Self::masked_maxima`]. Both matrices need the same shape
    /// and finite values at all eligible slots, even at losing actions.
    pub fn masked_argmax<Q, M>(
        &self,
        actions: usize,
        scores: &[Q],
        critic: &[Q],
        mask: &[M],
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<CudaRootValues, Error> {
        Input {
            actions,
            scores,
            critic,
            mask,
        }
        .submit::<true>(self, read, enabled)
    }
}

struct Input<'a, Q, M> {
    actions: usize,
    scores: &'a [Q],
    critic: &'a [Q],
    mask: &'a [M],
}

struct Winners<'a> {
    scores: &'a mut [f64],
    payoffs: Option<&'a mut [f64]>,
    slots: Option<&'a mut [u32]>,
}

#[inline(always)]
fn live(row: usize, valid: [bool; LANES], best: &[f64; LANES]) -> Result<usize, Error> {
    if !valid.into_iter().all(|v| v) {
        return Err(Error::Numerical { row });
    }
    let live = best.iter().filter(|q| q.is_finite()).count();
    if live == 0 {
        return Err(Error::Root { row });
    }
    Ok(live)
}

impl<Q, M> Input<'_, Q, M> {
    fn submit<const PAIR: bool>(
        self,
        staging: &RootStaging,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<CudaRootValues, Error> {
        let Self {
            actions,
            scores,
            critic,
            mask,
        } = self;
        let rows = crate::targets::shape(actions, scores.len(), None, Some(mask.len()))?;
        if critic.len() != scores.len() {
            return Err(Error::Dimensions);
        }
        dimensions(rows, scores.len())?;
        if actions <= LANES {
            let block = if PAIR {
                staging.masked_pair(actions, scores, critic, mask, read, enabled)?
            } else {
                staging.masked(actions, scores, mask, None, read, enabled)?
            };
            return CudaRootValues::maximum(block, staging.device(), None);
        }
        #[cfg(target_arch = "x86_64")]
        let width = if actions >= 64 && super::wide::can_pack() {
            wide::WIDTH
        } else {
            LANES
        };
        #[cfg(not(target_arch = "x86_64"))]
        let width = LANES;
        let reserve = rows * width;
        let mut packed = Column::reserve(reserve, Some(staging));
        let mut payoffs = PAIR.then(|| Column::reserve(reserve, Some(staging)));
        let mut order = PAIR.then(|| Column::reserve(reserve, Some(staging)));
        let out = Winners {
            scores: packed.writable()?,
            payoffs: payoffs.as_mut().map(Column::writable).transpose()?,
            slots: order.as_mut().map(Column::writable).transpose()?,
        };
        #[cfg(target_arch = "x86_64")]
        let min_eligible = if width == wide::WIDTH {
            // SAFETY: Runtime checks cover the required extensions. Only
            // complete groups use vector loads, even on the last row.
            unsafe { self.compact::<PAIR>(out, read, enabled) }
        } else if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime detection covers the only extension.
            unsafe { self.wide::<PAIR>(out, read, enabled) }
        } else {
            self.pack::<PAIR>(out, read, enabled)
        }?;
        #[cfg(not(target_arch = "x86_64"))]
        let min_eligible = self.pack::<PAIR>(out, read, enabled)?;
        CudaRootValues::maximum(
            RootUpload {
                actions: width,
                scores: packed,
                critic: payoffs,
                visits: None,
                support: Support {
                    rows,
                    min_eligible,
                    missing_visits: None,
                },
            },
            staging.device(),
            order,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn wide<const PAIR: bool>(
        &self,
        out: Winners<'_>,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        self.pack::<PAIR>(out, read, enabled)
    }

    // Retain the small single-column loop. Carrying the critic and
    // original slots through the same closure inhibited vectorization.
    #[inline(always)]
    fn single(
        &self,
        out: &mut [f64],
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        let mut min_eligible = LANES;
        for (row, ((q, m), dest)) in self
            .scores
            .chunks_exact(self.actions)
            .zip(self.mask.chunks_exact(self.actions))
            .zip(out.as_chunks_mut::<LANES>().0)
            .enumerate()
        {
            let mut best = [f64::NEG_INFINITY; LANES];
            let mut valid = [true; LANES];
            let mut first_zero = None;
            let (groups, tail) = q.as_chunks::<LANES>();
            let (flags, last) = m.as_chunks::<LANES>();
            for (x, mask) in groups.iter().zip(flags) {
                for ((v, flag), (ok, high)) in
                    x.iter().zip(mask).zip(valid.iter_mut().zip(&mut best))
                {
                    let score = read(v);
                    let on = enabled(flag);
                    *ok &= !on | score.is_finite();
                    if on && score == 0. && first_zero.is_none() {
                        first_zero = Some(score);
                    }
                    if on & (score > *high) {
                        *high = score;
                    }
                }
            }
            for ((v, flag), (ok, high)) in
                tail.iter().zip(last).zip(valid.iter_mut().zip(&mut best))
            {
                let score = read(v);
                let on = enabled(flag);
                *ok &= !on | score.is_finite();
                if on && score == 0. && first_zero.is_none() {
                    first_zero = Some(score);
                }
                if on & (score > *high) {
                    *high = score;
                }
            }
            min_eligible = min_eligible.min(live(row, valid, &best)?);
            dest.copy_from_slice(&best);
            if let Some(x) = first_zero {
                for v in dest {
                    if *v == 0. {
                        *v = x;
                    }
                }
            }
        }
        Ok(min_eligible)
    }

    #[inline(always)]
    fn pack<const PAIR: bool>(
        &self,
        out: Winners<'_>,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        if !PAIR {
            return self.single(out.scores, read, enabled);
        }
        let payoffs = out.payoffs.ok_or(Error::Dimensions)?;
        let indices = out.slots.ok_or(Error::Dimensions)?;
        let mut min_eligible = LANES;
        for (row, (((q, y), m), dest)) in self
            .scores
            .chunks_exact(self.actions)
            .zip(self.critic.chunks_exact(self.actions))
            .zip(self.mask.chunks_exact(self.actions))
            .zip(out.scores.as_chunks_mut::<LANES>().0)
            .enumerate()
        {
            let mut best = [f64::NEG_INFINITY; LANES];
            let mut valid = [true; LANES];
            let mut values = [0.; LANES];
            let mut slots = [u32::MAX; LANES];
            let mut update = |base: usize, group: &[Q], other: &[Q], flags: &[M]| {
                for (j, (((v, p), flag), (((ok, high), value), slot))) in group
                    .iter()
                    .zip(other)
                    .zip(flags)
                    .zip(
                        valid
                            .iter_mut()
                            .zip(&mut best)
                            .zip(&mut values)
                            .zip(&mut slots),
                    )
                    .enumerate()
                {
                    let score = read(v);
                    let payoff = read(p);
                    let on = enabled(flag);
                    *ok &= !on | (score.is_finite() & payoff.is_finite());
                    if on & (score > *high) {
                        *high = score;
                        *value = payoff;
                        *slot = (base + j) as u32;
                    }
                }
            };
            let (groups, tail) = q.as_chunks::<LANES>();
            let (critics, rest) = y.as_chunks::<LANES>();
            let (flags, last) = m.as_chunks::<LANES>();
            for (i, ((x, c), mask)) in groups.iter().zip(critics).zip(flags).enumerate() {
                update(i * LANES, x, c, mask);
            }
            update(groups.len() * LANES, tail, rest, last);
            min_eligible = min_eligible.min(live(row, valid, &best)?);
            dest.copy_from_slice(&best);
            let range = row * LANES..(row + 1) * LANES;
            payoffs
                .get_mut(range.clone())
                .ok_or(Error::Dimensions)?
                .copy_from_slice(&values);
            indices
                .get_mut(range)
                .ok_or(Error::Dimensions)?
                .copy_from_slice(&slots);
        }
        Ok(min_eligible)
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;
    use arbolearn::root::Rule;
    use std::cell::Cell;

    #[test]
    fn first_slot_precedes_lane_order_and_losers_still_get_checked() {
        let pool = RootStaging::new(0, 1 << 20);
        for width in [2, 31, 32, 33, 64, 127, 128, 256, 512, 513, 1027] {
            let mut q = vec![-f64::MAX; 3 * width];
            let mut v = (0..q.len()).map(|x| x as f64).collect::<Vec<_>>();
            let mut mask = vec![true; q.len()];
            q[1] = 0.;
            if width > 32 {
                q[32] = -0.;
            }
            mask[width] = false;
            v[width] = f64::INFINITY;
            q[3 * width - 1] = f64::MAX;
            let reads = Cell::new(0);
            let check = |w, s: &[f64], c: &[f64], m: &[bool]| {
                pool.masked_argmax(
                    w,
                    s,
                    c,
                    m,
                    |&x| {
                        reads.set(reads.get() + 1);
                        x
                    },
                    |&f| f,
                )
            };
            let mut batch = pool
                .masked_pair(width, &q, &v, &mask, |&x| x, |&m| m)
                .unwrap()
                .upload(0);
            let got = check(width, &q, &v, &mask).unwrap().read().unwrap();
            assert_eq!(reads.get(), 2 * q.len());
            assert_eq!(
                got.as_slice(),
                &[1., (width + 1) as f64, (3 * width - 1) as f64]
            );
            assert_eq!(got.as_slice(), batch.values(Rule::Argmax).unwrap());
            assert_eq!(
                check(width, &q, &v[1..], &mask).err(),
                Some(Error::Dimensions)
            );
            v[2 * width] = f64::NAN;
            assert_eq!(
                check(width, &q, &v, &mask).err(),
                Some(Error::Numerical { row: 2 })
            );
            mask[2 * width..].fill(false);
            assert_eq!(
                check(width, &q, &v, &mask).err(),
                Some(Error::Root { row: 2 })
            );
        }
    }

    #[test]
    fn tie_breaking_uses_original_slots_within_and_between_packed_lanes() {
        let pool = RootStaging::new(0, 1 << 20);
        for width in [64, 65, 71, 79, 93, 96, 127, 256, 257] {
            let slots: Vec<_> = (0..width * 32).map(|i| i as f64).collect();
            let mut scores = vec![f64::NAN; slots.len()];
            let mut mask = vec![false; slots.len()];
            let mut expected = Vec::new();
            for row in 0..32 {
                let i = row * width + row;
                for j in [i, i + 8, i + 16, i + 32, row * width + width - 1] {
                    mask[j] = true;
                    scores[j] = -0.;
                }
                scores[i] = 0.;
                expected.push(slots[i]);
            }
            let got = pool
                .masked_argmax(width, &scores, &slots, &mask, |&x| x, |&on| on)
                .unwrap()
                .read()
                .unwrap();
            assert_eq!(got.as_slice(), expected);
        }
    }

    #[test]
    fn one_read_handles_partial_warps_extremes_and_invalid_tails() {
        let pool = RootStaging::new(0, 1 << 20);
        for width in [1, 15, 32, 33, 63, 128, 255, 512, 513, 1025] {
            let mut q: Vec<_> = (0..width * 5)
                .map(|i| ((i * 7) % 157) as f64 - 100.)
                .collect();
            let mut flags = vec![true; q.len()];
            q[..width].fill(-f64::MAX);
            q[width..2 * width].fill(-0.);
            q[2 * width] = f64::MAX;
            if width > 1 {
                q[3 * width] = f64::NAN;
                flags[3 * width] = false;
            }
            let mut batch = pool
                .masked(width, &q, &flags, None, |&v| v, |&m| m)
                .unwrap()
                .upload(0);
            let n = Cell::new(0);
            let got = pool
                .masked_maxima(
                    width,
                    &q,
                    &flags,
                    |&v| {
                        n.set(n.get() + 1);
                        v
                    },
                    |&m| m,
                )
                .unwrap()
                .read()
                .unwrap();
            assert_eq!(n.get(), q.len());
            assert_eq!(got.as_slice(), batch.values(Rule::Argmax).unwrap());
            q[5 * width - 1] = f64::INFINITY;
            assert_eq!(
                pool.masked_maxima(width, &q, &flags, |&v| v, |&m| m).err(),
                Some(Error::Numerical { row: 4 })
            );
            flags[4 * width..].fill(false);
            assert_eq!(
                pool.masked_maxima(width, &q, &flags, |&v| v, |&m| m).err(),
                Some(Error::Root { row: 4 })
            );
        }
    }
}
