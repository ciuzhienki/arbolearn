//! State-only CUDA snapshots can encode the continuation flag in the
//! sign of the effective task discount. A negative discount means
//! bootstrap only. Zero always ends the transition. No precision is
//! lost, even for the smallest positive subnormal.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(any(test, feature = "cuda"))]
mod masks;

use super::{Error, VTraceColumns, mixture};
use crate::returns::columns::{probability, unit};
use std::hint::select_unpredictable as choose;

impl<N, F> VTraceColumns<'_, N, F> {
    pub(crate) fn transfer_with<B: From<Vec<f64>>>(
        &self,
        centered: Option<f64>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<B, Error> {
        // The terminal row always bootstraps without continuation.
        // An explicit end marker there is common. Detect that layout
        // before decoding flags on every edge of a long upload.
        let n = self.rewards.len();
        let mut columns = Self { ..*self };
        if n >= 4096 {
            self.check_lengths()?;
            if let Some(cuts) = self.cuts
                && !cuts
                    .split_at(n - self.lanes)
                    .0
                    .chunks(256)
                    .any(|chunk| chunk.iter().fold(false, |cut, x| cut | flag(x)))
            {
                columns.cuts = None;
            }
            if centered.is_none()
                && let Some(batch) = columns.compact(&number, &flag, &reserve, &writable)?
            {
                return Ok(batch);
            }
        }
        columns.dense_with(centered, number, flag, reserve, writable)
    }

    // Values for live, uncut edges must also be the next row's
    // baseline. A reset can have an independent bootstrap. Fall back
    // on the regular layout for unequal estimates or exceptional rows.
    fn compact<B>(
        &self,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<Option<B>, Error> {
        let n = self.rewards.len();
        let (same, independent) = self.sharing(&number, &flag);
        if independent {
            return Ok(None);
        }
        let mut storage = reserve(3 * n);
        let data = writable(&mut storage)?;
        if data.len() != 3 * n {
            return Err(Error::Dimensions);
        }
        let (reward, rest) = data.split_at_mut(n);
        let (discount, next) = rest.split_at_mut(n);
        let valid = self.fill_compact([reward, discount, next], same, number, flag);
        Ok(valid.then_some(storage))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn shared_state(
        &self,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<Option<bool>, Error> {
        self.check_lengths()?;
        let (same, independent) = self.sharing(number, flag);
        Ok((!independent).then_some(same))
    }

    // Retain the suffix, including any next baseline beyond the
    // end of this transfer. An upload boundary is not a trace cut.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn suffix(&self, start: usize) -> Self {
        let rewards = self.rewards.split_at(start).1;
        Self {
            // A block may begin inside the terminal row. In that case
            // every remaining edge must bootstrap with no continuation.
            lanes: self.lanes.min(rewards.len()),
            rewards,
            discounts: self.discounts.split_at(start).1,
            values: self.values.split_at(start).1,
            next_values: self.next_values.split_at(start).1,
            target: self.target.map(|s| s.split_at(start).1),
            behavior: self.behavior.map(|s| s.split_at(start).1),
            cuts: self.cuts.map(|s| s.split_at(start).1),
        }
    }

    // Write all three planes in a single pass. Every probability and
    // reward participates in validation even if the effective discount
    // is zero. On failure the dense path still locates the first error.
    pub(crate) fn fill_compact(
        &self,
        out: [&mut [f64]; 3],
        same: bool,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        match (self.target.is_some(), self.cuts.is_some()) {
            (false, false) => self.encode::<false, false, 8, 0, false>(out, same, number, flag),
            (false, true) => self.encode::<false, true, 8, 0, false>(out, same, number, flag),
            (true, false) => self.encode::<true, false, 8, 0, false>(out, same, number, flag),
            (true, true) => self.encode::<true, true, 8, 0, false>(out, same, number, flag),
        }
    }

    // The two loops separate the terminal row so the open-edge check
    // never crosses the end of the baseline column.
    #[inline(always)]
    #[allow(clippy::indexing_slicing)]
    fn encode<
        const OFF: bool,
        const CUT: bool,
        const WIDTH: usize,
        const LEAD: usize,
        const MASKS: bool,
    >(
        &self,
        [rewards, discounts, next]: [&mut [f64]; 3],
        same: bool,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        let n = rewards.len();
        let m = (self.rewards.len() - self.lanes).min(n);
        let target = self.target.unwrap_or(self.discounts);
        let behavior = self.behavior.unwrap_or(self.discounts);
        let flags = self.cuts.unwrap_or_default();
        let baseline = if same {
            self.next_values
        } else {
            &self.values[self.lanes..]
        };
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        #[cfg(target_arch = "x86_64")]
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if m >= 64 && WIDTH >= 8 && crate::returns::avx512::available() {
            start = m / 8 * 8;
            // SAFETY: AVX-512F and DQ were detected above. The loop only
            // accesses complete groups before the terminal row.
            if !unsafe {
                self.eight::<OFF, CUT, LEAD, MASKS>(
                    [rewards, discounts, next],
                    same,
                    n >= if OFF { 262144 } else { 131072 },
                    &number,
                    &flag,
                )
            } {
                return false;
            }
        } else if !MASKS && m >= 64 && WIDTH >= 4 && crate::returns::avx2::has_fma() {
            start = m / 4 * 4;
            // SAFETY: AVX2 and FMA are available. The routine bounds all accesses
            // by slicing each column into complete four-element chunks.
            if !unsafe { self.blocks::<OFF, CUT>([rewards, discounts, next], same, &number, &flag) }
            {
                return false;
            }
        }
        let mut valid = true;
        let mut put = |i: usize, cut: bool, expected: f64| {
            let reward = number(&self.rewards[i]);
            let d = number(&self.discounts[i]);
            let value = number(&self.values[i]);
            valid &= reward.is_finite() & unit(d) & value.is_finite();
            let (r, effective) = if OFF {
                let (p, mu) = (number(&target[i]), number(&behavior[i]));
                valid &= unit(p) & probability(mu);
                let rho = choose(p >= mu, mu, p) / mu;
                let r = mixture(reward, value, rho);
                valid &= r.is_finite();
                (r, rho * d)
            } else {
                (reward, d)
            };
            let live = effective != 0.;
            let open = live & !cut;
            let child = choose(live, number(&self.next_values[i]), 0.);
            valid &= child.is_finite() & (!open | (child.to_bits() == expected.to_bits()));
            rewards[i] = r;
            if MASKS {
                // Bits 0..8 mark live bootstraps. Bits 8..16 indicate
                // continuation of the trace. The last row never continues.
                valid &= effective.to_bits() == 0 || effective == 1.;
                let code = u16::from(live) | (u16::from(open) << 8);
                let slot = &mut discounts[i / 8];
                let prev = if i.is_multiple_of(8) { 0 } else { *slot as u16 };
                *slot = f64::from(prev | (code << (i % 8)));
            } else {
                discounts[i] = choose(open, effective, -effective);
            }
            next[i] = child;
        };
        for i in start..m {
            put(i, CUT && flag(&flags[i]), number(&baseline[i]));
        }
        for i in m..n {
            put(i, true, 0.);
        }
        valid
    }
}

#[cfg(test)]
mod widths;

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(data: VTraceColumns<'_>) -> Result<Vec<f64>, Error> {
        data.transfer_with(
            None,
            |x| *x,
            |x| *x,
            |n| vec![f64::NAN; n],
            |x| Ok(x.as_mut_slice()),
        )
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn terminal_cut_flags_are_redundant_but_the_penultimate_row_matters() -> Result<(), Error> {
        let lanes = 5;
        let n = 4105;
        let values = vec![3.; n + lanes];
        let rewards = vec![0.25; n];
        let discounts = vec![0.75; n];
        let rows = VTraceColumns {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            values: &values[..n],
            next_values: &values[lanes..],
            target: None,
            behavior: None,
            cuts: None,
        };
        for center in [None, Some(0.875)] {
            let pack = |flags: Option<&[u8]>| {
                VTraceColumns {
                    cuts: flags,
                    ..rows
                }
                .transfer_with(
                    center,
                    |x| *x,
                    |x| *x != 0,
                    |n| vec![f64::NAN; n],
                    |x| Ok(x.as_mut_slice()),
                )
            };
            let plain = pack(None)?;
            let mut cuts = vec![0; n];
            cuts[n - lanes..].fill(9);
            assert_eq!(plain, pack(Some(&cuts))?);
            for i in [0, 255, 256, n - lanes - 1] {
                cuts[i] = 2;
                let split = pack(Some(&cuts))?;
                assert_eq!(
                    split[n + i],
                    if center.is_some() { 0. } else { -plain[n + i] }
                );
                assert_eq!(plain[i], split[i]);
                cuts[i] = 0;
            }
            assert!(matches!(pack(Some(&cuts[1..])), Err(Error::Dimensions)));
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn upload_can_split_the_last_row_at_any_lane() -> Result<(), Error> {
        let b = 100;
        let n = b * 2622;
        let path: Vec<_> = (0..n + b).map(|i| (i % 383) as f64 / 128.).collect();
        let ones = vec![1.; n];
        let state = VTraceColumns::from_path(b, &ones, &ones, &path)?;
        let next = state.next_values.to_vec();
        for shared in [false, true] {
            let data = VTraceColumns {
                next_values: if shared { state.next_values } else { &next },
                ..state
            };
            let full = packed(data)?;
            for tail in [1, 56, 99, 100, 101, 257] {
                let start = n - tail;
                let mut buf = vec![f64::NAN; 3 * tail];
                let (r, rest) = buf.split_at_mut(tail);
                let (d, c) = rest.split_at_mut(tail);
                assert!(
                    data.suffix(start)
                        .fill_compact([r, d, c], shared, |x| *x, |x| *x)
                );
                for (plane, expected) in buf.chunks_exact(tail).zip(full.chunks_exact(n)) {
                    assert!(
                        plane
                            .iter()
                            .zip(&expected[start..])
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn non_finite_inputs_in_any_lane_keep_the_first_row_error() {
        let n = 8193;
        let ones = vec![1.; n];
        let zeros = vec![0.; n];
        let base = VTraceColumns {
            lanes: 3,
            rewards: &ones,
            discounts: &ones,
            values: &ones,
            next_values: &ones,
            target: Some(&ones),
            behavior: Some(&ones),
            cuts: None::<&[bool]>,
        };
        for first in [68, 69, 70, 71, n - 5, n - 3] {
            let mut bad = ones.clone();
            bad[first] = f64::NAN;
            bad[n - 1] = f64::INFINITY;
            for columns in [
                VTraceColumns {
                    rewards: &bad,
                    ..base
                },
                VTraceColumns {
                    discounts: &bad,
                    ..base
                },
                VTraceColumns {
                    values: &bad,
                    ..base
                },
                VTraceColumns {
                    next_values: &bad,
                    ..base
                },
                VTraceColumns {
                    target: Some(&bad),
                    ..base
                },
                VTraceColumns {
                    behavior: Some(&bad),
                    ..base
                },
            ] {
                assert_eq!(packed(columns), Err(Error::Transition { row: first }));
            }
            let inactive = VTraceColumns {
                discounts: &zeros,
                next_values: &bad,
                ..base
            };
            assert_eq!(packed(inactive).map(|x| x.len()), Ok(3 * n));
        }
    }

    #[test]
    fn action_probabilities_and_extreme_interpolation_match_frozen_edges() -> Result<(), Error> {
        let lanes = 9;
        let n = lanes * 509;
        let r = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    -0.
                } else {
                    i as f64 / 101. - 2.
                }
            })
            .collect::<Vec<_>>();
        let v = (0..n + lanes)
            .map(|i| (i % 71) as f64 / 73. - 0.5)
            .collect::<Vec<_>>();
        let mut d = vec![0.97; n];
        let mut p: Vec<_> = (0..n).map(|i| (i % 37) as f64 / 36.).collect();
        let mut mu = vec![0.69; n];
        let mut flags = vec![false; n];
        let mut child = v[lanes..].to_vec();
        d[7] = -0.;
        d[12] = f64::from_bits(1);
        p[2] = f64::from_bits(1);
        p[4] = -0.;
        mu[2] = f64::from_bits(2);
        mu[11] = f64::from_bits(1);
        flags[12] = true;
        child[12] = -9.;
        child[7] = f64::NAN;
        let columns = VTraceColumns {
            lanes,
            rewards: &r,
            discounts: &d,
            values: &v[..n],
            next_values: &child,
            target: Some(&p),
            behavior: Some(&mu),
            cuts: Some(&flags),
        };
        let dense = columns.prepare()?.into_dense();
        let compact = packed(columns)?;
        assert_eq!(compact.len(), 3 * n);
        for i in 0..n {
            assert_eq!(compact[i].to_bits(), dense[i].to_bits());
            assert_eq!(compact[n + i].abs().to_bits(), dense[n + i].abs().to_bits());
            assert_eq!(compact[2 * n + i].to_bits(), dense[2 * n + i].to_bits());
            assert_eq!(compact[n + i] > 0., dense[3 * n + i] > 0.);
        }
        let mut invalid = mu.clone();
        invalid[3] = 0.;
        invalid[n - 3] = f64::NAN;
        assert_eq!(
            packed(VTraceColumns {
                behavior: Some(&invalid),
                ..columns
            }),
            Err(Error::Transition { row: 3 })
        );
        Ok(())
    }

    #[test]
    fn discount_magnitude_is_exact_and_cuts_preserve_their_own_bootstrap() -> Result<(), Error> {
        let lanes = 7;
        let n = lanes * 601;
        let m = n - lanes;
        let mut d = vec![1.; n];
        let mut path = vec![0.25; n + lanes];
        let r = vec![0.5; n];
        let mut cuts = vec![false; n];
        d[3] = f64::from_bits(1);
        d[4] = f64::from_bits(2);
        d[6] = -0.;
        cuts[3] = true;
        path[0] = -0.;
        let data = VTraceColumns::from_path(lanes, &r, &d, &path)?;
        let mut next = path[lanes..].to_vec();
        next[3] = 9.;
        next[6] = f64::NAN;
        let snapshot = |next: &[f64]| {
            packed(VTraceColumns {
                next_values: next,
                cuts: Some(&cuts),
                ..data
            })
        };
        let flat = snapshot(&next)?;
        assert_eq!(flat.len(), n * 3);
        for i in 0..n {
            assert_eq!(flat[i], r[i]);
            let stored = flat[n + i];
            assert_eq!(stored.abs().to_bits(), d[i].abs().to_bits());
            assert_eq!(stored > 0., d[i] > 0. && !cuts[i] && i < m);
            assert_eq!(flat[2 * n + i], if d[i] == 0. { 0. } else { next[i] });
        }
        next[m - 1] = f64::from_bits(next[m - 1].to_bits() + 1);
        assert_eq!(snapshot(&next)?.len(), 5 * n);
        next[m - 1] = f64::NAN;
        assert_eq!(snapshot(&next), Err(Error::Transition { row: m - 1 }));
        Ok(())
    }
}
