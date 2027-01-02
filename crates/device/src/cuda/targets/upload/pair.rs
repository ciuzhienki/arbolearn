//! Validate two matrices against one mask without rereading either input
//! or its packed representation. Only the selector is optional on output.

use super::{Column, Error, RootStaging, RootUpload, Support, dimensions};

impl RootStaging {
    /// Choose a policy using `scores` and evaluate it using `critic`.
    /// The same mask applies to both. Each input element is read once.
    /// Add counts with [`RootUpload::with_visits_from`] if needed.
    ///
    /// # Errors
    ///
    /// As for [`Self::masked`]. Both score columns must have matching
    /// lengths and finite values at every eligible slot.
    pub fn masked_pair<Q, M>(
        &self,
        actions: usize,
        scores: &[Q],
        critic: &[Q],
        mask: &[M],
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<RootUpload, Error> {
        Pair {
            actions,
            scores,
            critic,
            mask,
        }
        .capture(self, true, read, enabled)
    }

    /// Validate both tables as in [`Self::masked_pair`] but retain only
    /// the critic. Use this when counts determine the policy. All future
    /// reads of this snapshot, including score-based rules, see the critic.
    ///
    /// # Errors
    ///
    /// As for [`Self::masked_pair`].
    pub fn masked_critic<Q, M>(
        &self,
        actions: usize,
        scores: &[Q],
        critic: &[Q],
        mask: &[M],
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<RootUpload, Error> {
        Pair {
            actions,
            scores,
            critic,
            mask,
        }
        .capture(self, false, read, enabled)
    }
}

struct Pair<'a, Q, M> {
    actions: usize,
    scores: &'a [Q],
    critic: &'a [Q],
    mask: &'a [M],
}

impl<Q, M> Pair<'_, Q, M> {
    fn capture(
        &self,
        staging: &RootStaging,
        keep: bool,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<RootUpload, Error> {
        let slots = self.scores.len();
        let rows = crate::targets::shape(self.actions, slots, None, Some(self.mask.len()))?;
        if self.critic.len() != slots {
            return Err(Error::Dimensions);
        }
        dimensions(rows, slots)?;
        let mut values = Column::reserve(slots, Some(staging));
        let mut selector = keep.then(|| Column::reserve(slots, Some(staging)));
        let dest = values.writable()?;
        let out = selector.as_mut().map(Column::writable).transpose()?;
        #[cfg(target_arch = "x86_64")]
        let wide = slots >= 16384 && std::is_x86_feature_detected!("avx2");
        let min_eligible = {
            #[cfg(target_arch = "x86_64")]
            if slots >= 16384 && super::wide::can_pack() {
                let tables = super::wide::Tables {
                    actions: self.actions,
                    values: self.critic,
                    selector: self.scores,
                    flags: self.mask,
                };
                // SAFETY: can_pack() checks every required extension.
                unsafe {
                    match out {
                        Some(sel) => tables.pack::<true, true>(dest, sel, read, enabled),
                        None => tables.pack::<true, false>(dest, &mut [], read, enabled),
                    }
                }
            } else if wide {
                // SAFETY: Runtime detection above covers the only extension.
                unsafe { self.wide(dest, out, read, enabled) }
            } else {
                self.rows(dest, out, read, enabled)
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.rows(dest, out, read, enabled)
        }?;
        let (scores, critic) = match selector {
            Some(q) => (q, Some(values)),
            None => (values, None),
        };
        Ok(RootUpload {
            actions: self.actions,
            scores,
            critic,
            visits: None,
            support: Support {
                rows,
                min_eligible,
                missing_visits: None,
            },
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn wide(
        &self,
        values: &mut [f64],
        selector: Option<&mut [f64]>,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        self.rows(values, selector, read, enabled)
    }

    #[inline(always)]
    fn rows(
        &self,
        values: &mut [f64],
        selector: Option<&mut [f64]>,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        let n = self.actions;
        let mut smallest = n;
        let mut selectors = selector.map(|q| q.chunks_exact_mut(n));
        for (index, (((scores, critic), mask), dest)) in self
            .scores
            .chunks_exact(n)
            .zip(self.critic.chunks_exact(n))
            .zip(self.mask.chunks_exact(n))
            .zip(values.chunks_exact_mut(n))
            .enumerate()
        {
            let entries =
                scores
                    .iter()
                    .zip(critic)
                    .zip(mask)
                    .zip(dest)
                    .map(|(((x, y), m), slot)| {
                        let on = enabled(m);
                        let q = read(x);
                        let v = read(y);
                        *slot = std::hint::select_unpredictable(on, v, f64::NEG_INFINITY);
                        (on, q, q.is_finite() & v.is_finite())
                    });
            let count = if let Some(out) = selectors.as_mut().and_then(Iterator::next) {
                Support::eligible(
                    index,
                    entries.zip(out).map(|((on, q, valid), slot)| {
                        *slot = std::hint::select_unpredictable(on, q, f64::NEG_INFINITY);
                        (on, valid)
                    }),
                )?
            } else {
                Support::eligible(index, entries.map(|(on, _, valid)| (on, valid)))?
            };
            smallest = smallest.min(count);
        }
        Ok(smallest)
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn check_and_keep_share_one_read_per_input_entry() {
        let staging = RootStaging::new(0, 0);
        for n in [7, 257, 256, 512] {
            let slots = n * 73;
            let scores = vec![1.; slots];
            let mut critic = vec![2.; slots];
            let mut mask = vec![true; slots];
            mask[0] = false;
            critic[0] = f64::NAN;
            for keep in [true, false] {
                let reads = Cell::new(0);
                let flags = Cell::new(0);
                let score = |x: &f64| {
                    reads.set(reads.get() + 1);
                    *x
                };
                let enabled = |x: &bool| {
                    flags.set(flags.get() + 1);
                    *x
                };
                let batch = if keep {
                    staging.masked_pair(n, &scores, &critic, &mask, score, enabled)
                } else {
                    staging.masked_critic(n, &scores, &critic, &mask, score, enabled)
                }
                .unwrap();
                assert_eq!((reads.get(), flags.get()), (2 * slots, slots));
                assert_eq!(batch.support.min_eligible, n - 1);
                assert_eq!(batch.scores.values().unwrap()[0], f64::NEG_INFINITY);
                assert_eq!(
                    batch.scores.values().unwrap()[1],
                    if keep { 1. } else { 2. }
                );
                assert_eq!(batch.critic.is_some(), keep);
                if let Some(q) = &batch.critic {
                    assert_eq!(q.values().unwrap()[0], f64::NEG_INFINITY);
                    assert_eq!(q.values().unwrap()[slots - 1], 2.);
                }
            }
        }
    }

    #[test]
    fn masked_extremes_and_row_errors_survive_wide_capture() {
        let n = 256;
        let staging = RootStaging::new(0, 0);
        let mut q = vec![1.; n * 77];
        let mut v = vec![2.; q.len()];
        let mut flags = vec![63_u8; q.len()];
        let k = n * 44 + 121;
        q[k] = f64::INFINITY;
        v[k + 8] = f64::NAN;
        v[k - 3] = -0.;
        q[k + 5] = f64::from_bits(1);
        let capture = |enabled: &[u8], keep| {
            let args = Pair {
                actions: n,
                scores: &q,
                critic: &v,
                mask: enabled,
            };
            args.capture(&staging, keep, |&x| x, |&x| x != 0)
        };
        for keep in [true, false] {
            flags[k] = 1;
            flags[k + 8] = 1;
            assert_eq!(
                capture(&flags, keep).err(),
                Some(Error::Numerical { row: 44 })
            );
            flags[k] = 0;
            assert_eq!(
                capture(&flags, keep).err(),
                Some(Error::Numerical { row: 44 })
            );
            flags[k + 8] = 0;
            let batch = capture(&flags, keep).unwrap();
            assert_eq!(batch.support.min_eligible, 254);
            let critic = batch
                .critic
                .as_ref()
                .unwrap_or(&batch.scores)
                .values()
                .unwrap();
            assert_eq!(critic[k - 3].to_bits(), (-0_f64).to_bits());
            assert_eq!(critic[k], f64::NEG_INFINITY);
            if keep {
                assert_eq!(batch.scores.values().unwrap()[k + 5].to_bits(), 1);
            }
        }
        flags[9 * n..10 * n].fill(0);
        assert_eq!(capture(&flags, true).err(), Some(Error::Root { row: 9 }));
    }

    #[test]
    fn discarding_selector_still_checks_shapes_and_all_enabled_values() {
        let staging = RootStaging::new(0, 64);
        let capture = |q: &[f64], v: &[f64], mask: &[bool]| {
            staging.masked_critic(2, q, v, mask, |&x| x, |&x| x).err()
        };
        let q = [0.; 4];
        let invalid = [1., 2., f64::NAN, 3.];
        let mask = [true; 4];
        assert_eq!(capture(&q, &q[..3], &mask), Some(Error::Dimensions));
        assert_eq!(capture(&q, &q, &mask[..3]), Some(Error::Dimensions));
        assert_eq!(
            capture(&q, &invalid, &mask),
            Some(Error::Numerical { row: 1 })
        );
        assert_eq!(
            capture(&invalid, &q, &mask),
            Some(Error::Numerical { row: 1 })
        );
        assert_eq!(
            capture(&q, &q, &[true, true, false, false]),
            Some(Error::Root { row: 1 })
        );
        assert!(staging.fits_columns(4, false));
        assert!(!staging.fits_columns(4, true));
    }
}
