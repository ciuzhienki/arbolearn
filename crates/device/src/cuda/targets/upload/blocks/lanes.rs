//! Compress wide value-only rows before upload. Preserve each lane's
//! order, validate both inputs even at zero visits and retain a single
//! decoded row for the rare scaled or cancellation-sensitive calculation.

use super::super::wide;
use super::*;
use crate::cuda::targets::Mean;
use cubecl::prelude::*;
use std::arch::x86_64::*;

mod paired;
mod soft;

const LANES: usize = 32;
// FPCLASS selects quiet and signaling NaNs and both infinities.
const NONFINITE: i32 = 0x99;
pub(super) const FIELDS: usize = 4;

pub(super) struct Stream<'a, 'b, Q, N, M> {
    input: &'a RootSlices<'b, Q, N, M>,
    rule: Rule,
    paired: Option<f64>,
    rows: usize,
    block_rows: usize,
}

fn available(width: usize) -> bool {
    (64..=4096).contains(&width)
        && wide::enabled(width)
        && std::is_x86_feature_detected!("avx512dq")
}

impl<'a, 'b, Q, N, M> Stream<'a, 'b, Q, N, M> {
    // Called after checking all column lengths and resolving implicit visits.
    pub(super) fn new(
        input: &'a RootSlices<'b, Q, N, M>,
        rule: Rule,
        block_rows: usize,
    ) -> Option<Self> {
        // A short visit row saves little transfer space after packing,
        // and the host pays the reduction cost once per row. Send these
        // columns together and let the short CUDA reduction handle them.
        if rule == Rule::Visits && input.actions <= 64 {
            return None;
        }
        // In the T4 transfer benchmark a pair of 8 MiB score columns
        // pays for computing exponentials during the host read. Keep
        // smaller pairs and all single-network softmax rows on the device.
        if matches!(rule, Rule::Boltzmann(_))
            && (input.critic.is_none() || input.scores.len() < 1 << 20)
        {
            return None;
        }
        Self::supported(input, rule, block_rows)
    }

    pub(super) fn supported(
        input: &'a RootSlices<'b, Q, N, M>,
        rule: Rule,
        block_rows: usize,
    ) -> Option<Self> {
        // Visit counts on narrow rows also fit inside one set of
        // registers. Compress them before transferring either table.
        let short = rule == Rule::Visits
            && matches!(input.actions, 8 | 16 | 24 | 32)
            && wide::can_pack()
            && std::is_x86_feature_detected!("avx512dq");
        if !short && !available(input.actions) {
            return None;
        }
        let paired = match rule {
            Rule::Boltzmann(_) => None,
            Rule::EpsilonGreedy(e)
                if input.critic.is_some()
                    && e < 1.
                    && (e == 0. || e >= input.actions as f64 * f64::MIN_POSITIVE) =>
            {
                Some(e)
            }
            _ => {
                if matches!(Mean::for_rule(rule, input.actions)?, Mean::Peak(_)) {
                    return None;
                }
                None
            }
        };
        Some(Self {
            input,
            rule,
            paired,
            rows: input.scores.len() / input.actions,
            block_rows,
        })
    }

    pub(super) fn submit(
        self,
        staging: &RootStaging,
        client: Client,
        output: Buffer,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<CudaRootValues, Error> {
        let mut scratch = Scratch::new(
            self.input.actions,
            self.paired.is_some() || matches!(self.rule, Rule::Boltzmann(_)),
        );
        let epsilon = match self.rule {
            Rule::EpsilonGreedy(e) if self.paired.is_none() => e,
            _ => 1.,
        };
        for start in (0..self.rows).step_by(self.block_rows) {
            let end = self.rows.min(start.saturating_add(self.block_rows));
            let n = end - start;
            let mut column = Column::reserve(n * FIELDS, Some(staging));
            let dest = column.writable()?;
            self.pack(start, dest, &mut scratch, &score, &count, &mask)?;
            let packed = column.send(&client, staging.device());
            let dst = output.section::<f64>(start, n)?;
            reduce::launch(
                &client,
                CubeCount::Static(n.div_ceil(128) as u32, 1, 1),
                CubeDim::new(&client, 128),
                epsilon,
                packed.arg(),
                dst.arg(),
            );
            if end < self.rows || self.rows <= self.block_rows {
                crate::cuda::fence::flush(&client)?;
            }
        }
        Ok(CudaRootValues {
            client,
            output,
            status: None,
        })
    }

    fn pack(
        &self,
        start: usize,
        dest: &mut [f64],
        scratch: &mut Scratch,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<(), Error> {
        // SAFETY: The only constructor checks the complete feature set
        // and the width once. All source reads allow unaligned addresses.
        unsafe { self.pack_wide(start, dest, scratch, score, count, mask) }
    }

    // Keep a whole block in the same target feature context, so small
    // reductions can inline without crossing the SIMD boundary per row.
    #[target_feature(enable = "avx512dq,avx512f,avx512bw,avx512vl,avx2")]
    fn pack_wide(
        &self,
        start: usize,
        dest: &mut [f64],
        scratch: &mut Scratch,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<(), Error> {
        let input = self.input;
        let width = input.actions;
        for (j, meta) in dest.as_chunks_mut::<FIELDS>().0.iter_mut().enumerate() {
            let row = start + j;
            let range = row * width..(row + 1) * width;
            let src = Read {
                scores: input.scores.get(range.clone()).ok_or(Error::Dimensions)?,
                critic: input.critic.and_then(|v| v.get(range.clone())),
                visits: input.visits.and_then(|v| v.get(range.clone())),
                flags: input.mask.and_then(|v| v.get(range)),
            };
            // Specialize the inner reductions once per row. A supplied
            // count column must still be decoded for rules that ignore it.
            if self.rule != Rule::Visits
                && let Some(ns) = src.visits
            {
                for n in ns {
                    count(n);
                }
            }
            if let Rule::Boltzmann(t) = self.rule {
                let decoded = match src.critic {
                    Some(critic) => {
                        src.capture::<false, true, false>(critic, scratch, &score, &mask)
                    }
                    None => src.capture::<false, false, false>(&[], scratch, &score, &mask),
                };
                decoded.boltzmann(t, row, scratch, meta)?;
                continue;
            }
            if let Some(e) = self.paired {
                let critic = src.critic.ok_or(Error::Dimensions)?;
                let state = if e == 0. {
                    src.paired::<true>(critic, scratch, &score, &mask)
                } else {
                    src.paired::<false>(critic, scratch, &score, &mask)
                };
                state.finish(row, e, scratch, meta)?;
                continue;
            }
            let state = match (self.rule == Rule::Visits, src.critic.is_some()) {
                (true, true) => src.visits::<true>(scratch, &score, &count, &mask),
                (true, false) => src.visits::<false>(scratch, &score, &count, &mask),
                (false, true) => {
                    src.aggregate::<LANES, false, true>(scratch, &score, &count, &mask)
                }
                (false, false) => {
                    src.aggregate::<LANES, false, false>(scratch, &score, &count, &mask)
                }
            };
            state.finish(row, self.rule, scratch, meta)?;
        }
        Ok(())
    }
}

struct Read<'a, Q, N, M> {
    scores: &'a [Q],
    critic: Option<&'a [Q]>,
    visits: Option<&'a [N]>,
    flags: Option<&'a [M]>,
}

struct Scratch {
    selector: Vec<f64>,
    q: Vec<f64>,
    n: Vec<u32>,
}

impl Scratch {
    fn new(width: usize, paired: bool) -> Self {
        Self {
            selector: vec![0.; if paired { width } else { 0 }],
            q: vec![0.; width],
            n: vec![0; width],
        }
    }
}

struct State {
    dot: f64,
    mass: f64,
    low: f64,
    high: f64,
    invalid: bool,
}

impl State {
    fn finish(
        self,
        row: usize,
        rule: Rule,
        scratch: &Scratch,
        meta: &mut [f64; FIELDS],
    ) -> Result<(), Error> {
        if self.invalid {
            return Err(Error::Numerical { row });
        }
        if self.mass == 0. {
            return Err(Error::Root { row });
        }
        // A counted row keeps its visit weights. For unit weights,
        // masked entries in the private scratch copy are NaN. All live
        // inputs were checked before consulting either representation.
        let counts = (rule == Rule::Visits).then_some(scratch.n.as_slice());
        let support = || {
            scratch.q.iter().enumerate().map(|(i, q)| match counts {
                Some(ns) => ns.get(i).is_some_and(|&n| n > 0),
                None => q.is_finite(),
            })
        };
        if self.low == 0. && self.high == 0. {
            // Min/max on equal signed zeros need not keep the first slot.
            let slot = support().position(|on| on).ok_or(Error::Root { row })?;
            let first = *scratch.q.get(slot).ok_or(Error::Dimensions)?;
            *meta = [0., 1., first, first];
            return Ok(());
        }
        let peak = self.low.abs().max(self.high.abs());
        // Allow for the orders of both the host sum and the warp sum
        // near a cancellation. Each sum here sees only 32 partials.
        let cancellation = if let Rule::EpsilonGreedy(e) = rule
            && e != 1.
        {
            let mean = e * (self.dot / self.mass) + (1. - e) * self.high;
            mean.abs() <= peak * ((scratch.q.len() + 128) as f64 * f64::EPSILON)
        } else {
            // A balanced sum and the public row rule can disagree in
            // the lowest bits. Near cancellation those bits set the
            // entire value, including the ordering of two actions.
            self.low < 0.
                && self.high > 0.
                && self.dot.abs()
                    <= peak * (self.mass * (scratch.q.len() + 128) as f64 * f64::EPSILON)
        };
        if self.low != self.high
            && (peak > 1e288 || peak < f64::MIN_POSITIVE * 4294967296. || cancellation)
        {
            // The public score rule handles extreme exponents without
            // a second read of the original (possibly foreign) memory.
            let legal = support().collect::<Vec<_>>();
            let value = rule
                .expected_masked(&scratch.q, None, counts, Some(&legal))
                .map_err(|_| Error::Numerical { row })?;
            *meta = [0., 1., value, value];
        } else {
            *meta = [self.dot, self.mass, self.low, self.high];
        }
        Ok(())
    }
}

#[allow(clippy::indexing_slicing)]
#[cube(launch)]
fn reduce(epsilon: f64, partial: &[f64], out: &mut [f64]) {
    let row = ABSOLUTE_POS;
    if row < out.len() {
        let p = row * 4;
        let low = partial[p + 2];
        let high = partial[p + 3];
        let mean = partial[p] / partial[p + 1];
        let result = epsilon * mean + (1. - epsilon) * high;
        out[row] = if low == high {
            low
        } else {
            f64::min(high, f64::max(low, result))
        };
    }
}

mod reduction;
use reduction::sum;

impl<Q, N, M> Read<'_, Q, N, M> {
    #[inline]
    #[target_feature(enable = "avx512dq,avx512f,avx512bw,avx512vl,avx2")]
    fn visits<const PAIRED: bool>(
        &self,
        scratch: &mut Scratch,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> State {
        match self.scores.len() {
            8 => self.aggregate::<8, true, PAIRED>(scratch, score, count, mask),
            16 => self.aggregate::<16, true, PAIRED>(scratch, score, count, mask),
            24 => self.aggregate::<24, true, PAIRED>(scratch, score, count, mask),
            _ => self.aggregate::<LANES, true, PAIRED>(scratch, score, count, mask),
        }
    }

    // All slices cover the same whole number of groups, checked by
    // RootSlices::submit and Stream::supported. A group has one to four
    // arrays of eight. Inactive partial sums start at the identity.
    #[allow(clippy::indexing_slicing)]
    #[inline]
    #[target_feature(enable = "avx512dq,avx512f,avx512bw,avx512vl,avx2")]
    fn aggregate<const GROUP: usize, const COUNTED: bool, const PAIRED: bool>(
        &self,
        scratch: &mut Scratch,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> State {
        const {
            assert!(GROUP >= 8 && GROUP <= LANES && GROUP.is_multiple_of(8));
        }
        let mut low = [_mm512_set1_pd(f64::MAX); 4];
        let mut high = [_mm512_set1_pd(-f64::MAX); 4];
        let zero = _mm512_setzero_pd();
        let mut mass = [zero; 4];
        let mut active = 0u32;
        let mut dot = [zero; 4];
        let mut invalid = 0u8;
        let groups = self
            .scores
            .as_chunks::<GROUP>()
            .0
            .iter()
            .zip(self.critic.unwrap_or(self.scores).as_chunks::<GROUP>().0)
            .zip(scratch.q.as_chunks_mut::<GROUP>().0)
            .zip(scratch.n.as_chunks_mut::<GROUP>().0);
        let visits = self.visits.unwrap_or_default().as_chunks::<GROUP>().0;
        for (i, (((qs, ys), backup), saved)) in groups.enumerate() {
            let bits = if let Some(flags) = self.flags {
                wide::mask(&flags.as_chunks::<GROUP>().0[i], &mask)
            } else {
                u32::MAX
            };
            if !COUNTED {
                active += bits.count_ones();
            }
            for (lane, batch) in qs.as_chunks::<8>().0.iter().enumerate() {
                let enabled = (bits >> (8 * lane)) as u8;
                let x = wide::read(batch, &score);
                let y = if PAIRED {
                    wide::read(&ys.as_chunks::<8>().0[lane], &score)
                } else {
                    x
                };
                let bad = if PAIRED {
                    _mm512_fpclass_pd_mask::<NONFINITE>(x) | _mm512_fpclass_pd_mask::<NONFINITE>(y)
                } else {
                    !wide::finite(x)
                };
                invalid |= enabled & bad;
                let live = if COUNTED {
                    let slots = &visits[i].as_chunks::<8>().0[lane];
                    let mut decoded = [0; 8];
                    for (dst, src) in decoded.iter_mut().zip(slots) {
                        *dst = count(src);
                    }
                    // SAFETY: Both input and output hold eight u32 values.
                    let counts = &mut saved.as_chunks_mut::<8>().0[lane];
                    let weights = unsafe {
                        let weights = _mm256_maskz_mov_epi32(
                            enabled,
                            _mm256_loadu_si256(decoded.as_ptr().cast()),
                        );
                        _mm256_storeu_si256(counts.as_mut_ptr().cast(), weights);
                        weights
                    };
                    let n = _mm512_cvtepu32_pd(weights);
                    let paid = if PAIRED {
                        _mm256_test_epi32_mask(weights, weights)
                    } else {
                        _mm512_cmp_pd_mask::<_CMP_GT_OQ>(n, zero)
                    };
                    mass[lane] = _mm512_add_pd(mass[lane], n);
                    // Round before addition so opposite payoffs in
                    // the same lane with equal visit counts cancel.
                    dot[lane] = _mm512_add_pd(dot[lane], _mm512_maskz_mul_pd(paid, n, y));
                    paid
                } else {
                    dot[lane] = _mm512_mask_add_pd(dot[lane], enabled, dot[lane], y);
                    enabled
                };
                low[lane] = _mm512_mask_min_pd(low[lane], live, low[lane], y);
                high[lane] = _mm512_mask_max_pd(high[lane], live, high[lane], y);
                let backup = &mut backup.as_chunks_mut::<8>().0[lane];
                let copy = if COUNTED {
                    y
                } else {
                    _mm512_mask_mov_pd(_mm512_set1_pd(f64::NAN), enabled, y)
                };
                // SAFETY: A backup chunk is exactly eight doubles.
                unsafe { _mm512_storeu_pd(backup.as_mut_ptr(), copy) };
            }
        }
        for j in 1..(GROUP / 8) {
            mass[0] = _mm512_add_pd(mass[0], mass[j]);
            low[0] = _mm512_min_pd(low[0], low[j]);
            high[0] = _mm512_max_pd(high[0], high[j]);
        }
        // Even the largest supported row sums fewer than 2^45 visits.
        State {
            dot: sum(dot),
            mass: if COUNTED {
                _mm512_reduce_add_pd(mass[0])
            } else {
                f64::from(active)
            },
            low: _mm512_reduce_min_pd(low[0]),
            high: _mm512_reduce_max_pd(high[0]),
            invalid: invalid != 0,
        }
    }
}

#[cfg(test)]
mod tests;
