//! Preserve ties when the maximizing scores and the evaluated payoffs
//! come from different tables. A scratch row allows a second pass over
//! the decoded values without rereading a single foreign cell.
use super::*;

pub(super) struct Paired {
    first: usize,
    total: f64,
    winners: f64,
    count: usize,
    ties: usize,
    min: f64,
    max: f64,
    invalid: bool,
}

impl Paired {
    pub(super) fn finish(
        self,
        row: usize,
        e: f64,
        scratch: &Scratch,
        meta: &mut [f64; FIELDS],
    ) -> Result<(), Error> {
        if self.invalid {
            return Err(Error::Numerical { row });
        }
        if self.count == 0 || self.ties == 0 {
            return Err(Error::Root { row });
        }
        if self.min == self.max {
            let value = if self.min == 0. {
                // A purely greedy readout can skip the first legal slot.
                // With exploration every eligible action has positive mass.
                let i = if e == 0. {
                    self.first
                } else {
                    scratch
                        .selector
                        .iter()
                        .position(|x| x.is_finite())
                        .ok_or(Error::Root { row })?
                };
                *scratch.q.get(i).ok_or(Error::Dimensions)?
            } else {
                self.min
            };
            *meta = [0., 1., value, value];
            return Ok(());
        }
        let (dot, mass) = if e == 0. {
            (self.winners, self.ties as f64)
        } else {
            let explore = e / self.count as f64;
            let greedy = (1. - e) / self.ties as f64;
            (explore * self.total + greedy * self.winners, 1.)
        };
        let peak = self.min.abs().max(self.max.abs());
        let near_zero = dot.abs() <= peak * (mass * (scratch.q.len() + 128) as f64 * f64::EPSILON);
        if !(f64::MIN_POSITIVE * 4294967296. ..=1e288).contains(&peak) || near_zero {
            let active = scratch
                .selector
                .iter()
                .map(|x| x.is_finite())
                .collect::<Vec<_>>();
            let v = Rule::EpsilonGreedy(e)
                .expected_masked(&scratch.selector, Some(&scratch.q), None, Some(&active))
                .map_err(|_| Error::Numerical { row })?;
            *meta = [0., 1., v, v];
        } else {
            *meta = [dot, mass, self.min, self.max];
        }
        Ok(())
    }
}

pub(super) struct Capture {
    pub(super) top: f64,
    pub(super) minimum: [__m512d; 4],
    pub(super) maximum: [__m512d; 4],
    pub(super) count: usize,
    pub(super) invalid: bool,
    sum: [__m512d; 4],
}

impl<Q, N, M> Read<'_, Q, N, M> {
    #[allow(clippy::indexing_slicing)]
    #[inline]
    #[target_feature(enable = "avx512dq,avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn capture<const GREEDY: bool, const PAIRED: bool, const MEAN: bool>(
        &self,
        critic: &[Q],
        scratch: &mut Scratch,
        read: impl Fn(&Q) -> f64,
        mask: impl Fn(&M) -> u8,
    ) -> Capture {
        let mut invalid = 0u8;
        let low = _mm512_set1_pd(f64::NEG_INFINITY);
        let zero = _mm512_setzero_pd();
        let mut best = [low; 4];
        let mut minimum = [_mm512_set1_pd(f64::MAX); 4];
        let mut maximum = [low; 4];
        let mut sum = [zero; 4];
        let mut count = 0usize;
        let selectors = scratch.selector.as_chunks_mut::<8>().0;
        let payoffs = scratch.q.as_chunks_mut::<8>().0;
        let values = critic.as_chunks::<8>().0;
        for (chunk, group) in self.scores.as_chunks::<LANES>().0.iter().enumerate() {
            let bits = if let Some(flags) = self.flags {
                wide::mask(&flags.as_chunks::<LANES>().0[chunk], &mask)
            } else {
                u32::MAX
            };
            count += bits.count_ones() as usize;
            for (k, x) in group.as_chunks::<8>().0.iter().enumerate() {
                let j = chunk * 4 + k;
                let live = (bits >> (8 * k)) as u8;
                let x = wide::read(x, &read);
                let y = if PAIRED {
                    wide::read(&values[j], &read)
                } else {
                    x
                };
                // Mask only after testing both columns. A losing action's
                // payoff still has to be valid even for a greedy selector.
                invalid |= live
                    & (_mm512_fpclass_pd_mask::<NONFINITE>(x)
                        | _mm512_fpclass_pd_mask::<NONFINITE>(y));
                let eligible = _mm512_mask_mov_pd(low, live, x);
                best[k] = _mm512_max_pd(best[k], eligible);
                if !GREEDY {
                    if MEAN {
                        sum[k] = _mm512_mask_add_pd(sum[k], live, sum[k], y);
                    }
                    minimum[k] = _mm512_mask_min_pd(minimum[k], live, minimum[k], y);
                    maximum[k] = _mm512_mask_max_pd(maximum[k], live, maximum[k], y);
                }
                // SAFETY: Each scratch entry is a whole array of eight doubles.
                unsafe {
                    _mm512_storeu_pd(selectors[j].as_mut_ptr(), eligible);
                    _mm512_storeu_pd(payoffs[j].as_mut_ptr(), y);
                }
            }
        }
        for k in 1..4 {
            best[0] = _mm512_max_pd(best[0], best[k]);
        }
        let top = _mm512_reduce_max_pd(best[0]);
        Capture {
            top,
            minimum,
            maximum,
            sum,
            count,
            invalid: invalid != 0,
        }
    }

    #[allow(clippy::indexing_slicing)]
    #[inline]
    #[target_feature(enable = "avx512dq,avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn paired<const GREEDY: bool>(
        &self,
        critic: &[Q],
        scratch: &mut Scratch,
        read: impl Fn(&Q) -> f64,
        mask: impl Fn(&M) -> u8,
    ) -> Paired {
        let Capture {
            top,
            mut minimum,
            mut maximum,
            sum,
            count,
            invalid,
        } = self.capture::<GREEDY, true, true>(critic, scratch, read, mask);
        let zero = _mm512_setzero_pd();
        let selectors = scratch.selector.as_chunks::<8>().0;
        let payoffs = scratch.q.as_chunks::<8>().0;
        let mut ties = 0;
        let mut first = usize::MAX;
        let mut winners = [zero; 4];
        let best = _mm512_set1_pd(top);
        for (chunk, (xs, ys)) in selectors
            .as_chunks::<4>()
            .0
            .iter()
            .zip(payoffs.as_chunks::<4>().0)
            .enumerate()
        {
            let masks = std::array::from_fn(|k| {
                // SAFETY: The selector group contains eight initialized doubles per lane vector.
                let x = unsafe { _mm512_loadu_pd(xs[k].as_ptr()) };
                _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, best)
            });
            let bits = u32::from_le_bytes(masks);
            if bits == 0 {
                continue;
            }
            if GREEDY && ties == 0 {
                first = chunk * LANES + bits.trailing_zeros() as usize;
            }
            ties += bits.count_ones() as usize;
            for (k, share) in masks.into_iter().enumerate() {
                // SAFETY: Each decoded payoff vector has eight initialized doubles.
                let y = unsafe { _mm512_loadu_pd(ys[k].as_ptr()) };
                if GREEDY {
                    minimum[k] = _mm512_mask_min_pd(minimum[k], share, minimum[k], y);
                    maximum[k] = _mm512_mask_max_pd(maximum[k], share, maximum[k], y);
                }
                winners[k] = _mm512_mask_add_pd(winners[k], share, winners[k], y);
            }
        }
        // The unique winner is also its own minimum, maximum and mean.
        // Keep the original sign of zero and avoid three horizontal reductions.
        if GREEDY && ties == 1 {
            let value = scratch.q[first];
            return Paired {
                first,
                total: 0.,
                winners: value,
                count,
                ties,
                min: value,
                max: value,
                invalid,
            };
        }
        for k in 1..4 {
            minimum[0] = _mm512_min_pd(minimum[0], minimum[k]);
            maximum[0] = _mm512_max_pd(maximum[0], maximum[k]);
        }
        Paired {
            first,
            total: super::sum(sum),
            winners: super::sum(winners),
            count,
            ties,
            min: _mm512_reduce_min_pd(minimum[0]),
            max: _mm512_reduce_max_pd(maximum[0]),
            invalid,
        }
    }
}
