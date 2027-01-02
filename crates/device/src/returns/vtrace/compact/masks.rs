//! An on-policy upload often has exactly zero or unit discount.
//! Keep rewards and bootstrap values intact. Store two bit masks per
//! group of eight as an exactly representable, finite f64. This uses
//! one staging allocation and keeps both floating-point columns aligned.

use super::{Error, VTraceColumns};

impl<N, F> VTraceColumns<'_, N, F> {
    pub(crate) fn transfer_masks<B>(
        &self,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<Option<B>, Error> {
        self.check_lengths()?;
        if self.target.is_some()
            || self.discounts.iter().take(32).any(|x| {
                let d = number(x);
                d.to_bits() != 0 && d != 1.
            })
        {
            return Ok(None);
        }
        let (same, independent) = self.sharing(&number, &flag);
        if independent {
            return Ok(None);
        }
        let n = self.rewards.len();
        let size = 2 * n + n.div_ceil(8);
        let mut block = reserve(size);
        let data = writable(&mut block)?;
        if data.len() != size {
            return Err(Error::Dimensions);
        }
        let (rewards, rest) = data.split_at_mut(n);
        let (next, masks) = rest.split_at_mut(n);
        let out = [rewards, masks, next];
        // With regular resets there is one extra byte of flags per
        // row. Only inspect them when the upload has a nonterminal cut.
        let cut = self.cuts.is_some_and(|flags| {
            flags
                .split_at(n - self.lanes)
                .0
                .chunks(256)
                .any(|chunk| chunk.iter().fold(false, |any, x| any | flag(x)))
        });
        let valid = if cut {
            self.encode::<false, true, 8, 24, true>(out, same, number, flag)
        } else {
            self.encode::<false, false, 8, 24, true>(out, same, number, flag)
        };
        Ok(valid.then_some(block))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pack(rows: VTraceColumns<'_>) -> Result<Option<Vec<f64>>, Error> {
        rows.transfer_masks(|x| *x, |x| *x, |len| vec![f64::NAN; len], |block| Ok(block))
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn masks_match_every_dense_bit_across_lane_and_tail_widths() -> Result<(), Error> {
        for lanes in [1, 2, 3, 7, 8, 9, 16, 33, 64, 127] {
            for steps in [1, 2, 3, 9, 17, 97, 4097] {
                let n = lanes * steps;
                let rewards = (0..n).map(|i| -(i as f64) * 0.375).collect::<Vec<_>>();
                let values = (0..n + lanes).map(|i| i as f64 + 0.75).collect::<Vec<_>>();
                let discounts = (0..n).map(|i| f64::from(i % 11 != 3)).collect::<Vec<_>>();
                let flags = (0..n).map(|i| i % 13 == 4).collect::<Vec<_>>();
                let mut following = values[lanes..].to_vec();
                for i in 0..n {
                    if discounts[i] == 0. {
                        following[i] = f64::NAN;
                    } else if flags[i] {
                        following[i] = -8.;
                    }
                }
                for cuts in [true, false] {
                    let rows = VTraceColumns {
                        lanes,
                        rewards: &rewards,
                        discounts: &discounts,
                        values: &values[..n],
                        next_values: if cuts { &following } else { &values[lanes..] },
                        target: None,
                        behavior: None,
                        cuts: cuts.then_some(flags.as_slice()),
                    };
                    let actual = pack(rows)?.unwrap();
                    assert_eq!(actual.len(), 2 * n + n.div_ceil(8));
                    let mut expected = vec![f64::NAN; 3 * n];
                    let (r, dv) = expected.split_at_mut(n);
                    let (d, v) = dv.split_at_mut(n);
                    assert!(rows.fill_compact([r, d, v], !cuts, |x| *x, |x| *x));
                    for i in 0..n {
                        let mask = (actual[2 * n + i / 8] as u16) >> (i % 8);
                        let discount = f64::from(mask & 1);
                        let signed = if mask & 256 != 0 { discount } else { -discount };
                        assert_eq!(signed.to_bits(), d[i].to_bits());
                        assert_eq!(actual[i].to_bits(), r[i].to_bits());
                        assert_eq!(actual[n + i].to_bits(), v[i].to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn rejects_inexact_discounts_or_a_late_broken_bootstrap() -> Result<(), Error> {
        let n = 171;
        let mut discounts = vec![1.; n];
        let x = vec![1.; n];
        let mut child = x.clone();
        for i in [0, 42, 119, n - 3, n - 1] {
            for bad in [0.5, f64::NAN, 1_f64.next_down(), -0., -1.] {
                discounts[i] = bad;
                let rows = VTraceColumns {
                    lanes: 3,
                    rewards: &x,
                    discounts: &discounts,
                    values: &x,
                    next_values: &child,
                    target: None,
                    behavior: None,
                    cuts: None,
                };
                assert!(pack(rows)?.is_none());
            }
            discounts[i] = 1.;
        }
        child[n - 4] = 0.;
        let rows = VTraceColumns {
            lanes: 3,
            rewards: &x,
            discounts: &discounts,
            values: &x,
            next_values: &child,
            target: None,
            behavior: None,
            cuts: None,
        };
        assert!(pack(rows)?.is_none());
        assert_eq!(
            pack(VTraceColumns {
                behavior: Some(&x),
                ..rows
            }),
            Err(Error::Dimensions)
        );
        assert!(
            pack(VTraceColumns {
                behavior: Some(&x),
                target: Some(&x),
                ..rows
            })?
            .is_none()
        );
        Ok(())
    }
}
