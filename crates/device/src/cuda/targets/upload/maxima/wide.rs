//! Merge four subgroups of a warp before transferring the winners.

use super::super::wide;
use super::{Error, Input, LANES, Winners};

pub(super) const WIDTH: usize = 8;

impl<Q, M> Input<'_, Q, M> {
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn compact<const PAIR: bool>(
        &self,
        mut out: Winners<'_>,
        read: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, Error> {
        use std::arch::x86_64::*;

        let mut min_eligible = WIDTH;
        let rows = self
            .scores
            .chunks_exact(self.actions)
            .zip(self.critic.chunks_exact(self.actions))
            .zip(self.mask.chunks_exact(self.actions))
            .zip(out.scores.as_chunks_mut::<WIDTH>().0);
        for (row, (((q, y), mask), dest)) in rows.enumerate() {
            let mut best = [_mm512_set1_pd(f64::NEG_INFINITY); 4];
            let mut values = [_mm512_setzero_pd(); 4];
            let mut groups = [_mm256_set1_epi32(-1); 4];
            let mut invalid = 0u8;
            let mut live = 0u32;
            let mut first_zero = None;
            let chunks = q
                .as_chunks::<LANES>()
                .0
                .iter()
                .zip(y.as_chunks::<LANES>().0)
                .zip(mask.as_chunks::<LANES>().0);
            for (i, ((x, critic), flags)) in chunks.enumerate() {
                let on = wide::mask(flags, |f| u8::from(enabled(f)));
                live |= on;
                for (k, scores) in x.as_chunks::<8>().0.iter().enumerate() {
                    let allowed = (on >> (8 * k)) as u8;
                    let a = wide::read(scores, &read);
                    invalid |= allowed & !wide::finite(a);
                    if !PAIR && first_zero.is_none() {
                        let mask =
                            allowed & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, _mm512_setzero_pd());
                        if mask != 0 {
                            first_zero = Some(_mm512_cvtsd_f64(_mm512_maskz_compress_pd(mask, a)));
                        }
                    }
                    // A strict comparison retains the earliest equal score
                    // within each lane. The warp compares original slot IDs.
                    let better = allowed & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, best[k]);
                    best[k] = _mm512_mask_mov_pd(best[k], better, a);
                    if PAIR {
                        let b = wide::read(&critic.as_chunks::<8>().0[k], &read);
                        invalid |= allowed & !wide::finite(b);
                        values[k] = _mm512_mask_mov_pd(values[k], better, b);
                        groups[k] = _mm256_mask_mov_epi32(
                            groups[k],
                            better,
                            _mm256_set1_epi32((4 * i + k) as i32),
                        );
                    }
                }
            }
            // Reduce at most 31 remaining slots to one candidate.
            // Overlapping the last vector with its predecessor would
            // read some foreign cells twice. Also check masked-out
            // slots for presence, but allow their data to be nonfinite.
            let mut tail = (f64::NEG_INFINITY, 0., 0usize);
            for j in q.len() / LANES * LANES..q.len() {
                let score = read(&q[j]);
                let payoff = if PAIR { read(&y[j]) } else { score };
                let on = enabled(&mask[j]);
                invalid |= u8::from(on & !(score.is_finite() & payoff.is_finite()));
                if on && score > tail.0 {
                    tail = (score, payoff, j);
                }
            }
            if invalid != 0 {
                return Err(Error::Numerical { row });
            }
            let (score, payoff, slot) = tail;
            let lane = slot % WIDTH;
            if score > f64::NEG_INFINITY {
                live |= 1 << lane;
                if !PAIR && score == 0. && first_zero.is_none() {
                    first_zero = Some(score);
                }
            }
            if live == 0 {
                return Err(Error::Root { row });
            }
            let lanes = live.to_le_bytes().into_iter().fold(0, |a, b| a | b);
            min_eligible = min_eligible.min(lanes.count_ones() as usize);

            // A later register can hold an *earlier* tie from another warp.
            // Compare block IDs before discarding the losers. Slots fit in
            // u32, hence their quotients by eight fit in a signed i32.
            let mut high = best[0];
            let mut group = groups[0];
            let mut value = values[0];
            for k in 1..4 {
                let mut replace = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(best[k], high);
                if PAIR {
                    replace |= _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(best[k], high)
                        & _mm256_cmpgt_epi32_mask(group, groups[k]);
                    group = _mm256_mask_mov_epi32(group, replace, groups[k]);
                    value = _mm512_mask_mov_pd(value, replace, values[k]);
                }
                high = _mm512_mask_mov_pd(high, replace, best[k]);
            }
            if let Some(first) = first_zero {
                // Once lanes have been compacted their order cannot
                // resolve the sign of a tie. Encode it before upload.
                let mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(high, _mm512_setzero_pd());
                high = _mm512_mask_mov_pd(high, mask, _mm512_set1_pd(first));
            }
            // SAFETY: The output row has exactly eight doubles.
            unsafe { _mm512_storeu_pd(dest.as_mut_ptr(), high) };
            // Equal prefix scores always precede the tail. For a single
            // model every winning zero must carry the first zero's sign.
            let replace = score > dest[lane];
            if replace {
                dest[lane] = if score == 0. {
                    first_zero.unwrap_or(score)
                } else {
                    score
                };
            }
            if PAIR {
                let ys = &mut out
                    .payoffs
                    .as_deref_mut()
                    .ok_or(Error::Dimensions)?
                    .as_chunks_mut::<WIDTH>()
                    .0[row];
                let slots = &mut out
                    .slots
                    .as_deref_mut()
                    .ok_or(Error::Dimensions)?
                    .as_chunks_mut::<WIDTH>()
                    .0[row];
                // SAFETY: The slices hold exactly eight doubles and eight IDs.
                unsafe {
                    _mm512_storeu_pd(ys.as_mut_ptr(), value);
                    _mm256_storeu_si256(slots.as_mut_ptr().cast(), group);
                }
                for (k, slot) in slots.iter_mut().enumerate() {
                    if *slot != u32::MAX {
                        *slot = *slot * WIDTH as u32 + k as u32;
                    }
                }
                if replace {
                    ys[lane] = payoff;
                    slots[lane] = slot as u32;
                }
            }
        }
        Ok(min_eligible)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn partial_groups_read_every_slot_once_and_compare_original_indices() -> Result<(), Error> {
        if !wide::can_pack() {
            return Ok(());
        }
        for tail in 1..LANES {
            let width = LANES * 3 + tail;
            let mut scores = vec![f64::NAN; 3 * width];
            let mut flags = vec![false; scores.len()];
            let critic: Vec<_> = (0..scores.len()).map(|i| -(i as f64)).collect();
            for i in [
                width - 1,
                width + 27,
                2 * width - 1,
                3 * width - tail,
                3 * width - 1,
            ] {
                scores[i] = -0.;
                flags[i] = true;
            }
            scores[width + 27] = 0.;
            scores[3 * width - 1] = 5.;
            let source = Input {
                actions: width,
                scores: &scores,
                critic: &critic,
                mask: &flags,
            };
            let reads = Cell::new(0);
            let read = |v: &f64| {
                reads.set(reads.get() + 1);
                *v
            };
            let mut high = [0.; WIDTH * 3];
            let mut value = [0.; WIDTH * 3];
            let mut slots = [0u32; WIDTH * 3];
            let output = Winners {
                scores: &mut high,
                payoffs: Some(&mut value),
                slots: Some(&mut slots),
            };
            // SAFETY: The same feature check guards production calls.
            unsafe {
                source.compact::<true>(output, read, |&on| on)?;
            }
            assert_eq!(reads.replace(0), 2 * scores.len());
            for (row, selected) in [width - 1, 27, width - 1].into_iter().enumerate() {
                let k = WIDTH * row + selected % WIDTH;
                assert_eq!(slots[k] as usize, selected);
                assert_eq!(value[k], critic[width * row + selected]);
            }
            let output = Winners {
                scores: &mut high,
                payoffs: None,
                slots: None,
            };
            // SAFETY: Same runtime feature check as the paired case.
            unsafe {
                source.compact::<false>(output, read, |&on| on)?;
            }
            assert_eq!(reads.get(), scores.len());
            assert!(
                high[..WIDTH]
                    .iter()
                    .any(|x| x.to_bits() == (-0f64).to_bits())
            );
            assert!(
                high[WIDTH..2 * WIDTH]
                    .iter()
                    .filter(|&&x| x == 0.)
                    .all(|&x| x.is_sign_positive())
            );
            assert_eq!(high[2 * WIDTH + (width - 1) % WIDTH], 5.);
        }
        Ok(())
    }
}
