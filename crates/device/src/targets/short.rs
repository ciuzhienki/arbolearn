//! Process fixed-width action rows on NEON or AVX2. A rejected group is retried
//! by the generic implementation to preserve the order of row errors.

use super::{RootReadout, Rule, counts, softmax};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

pub(super) fn try_group(rows: RootReadout<'_>, pi: &mut [f64], values: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if (rows.actions > 32 && !matches!(rows.rule, Rule::EpsilonGreedy(e) if e > 0.))
            || !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt"))
        {
            return false;
        }
        // SAFETY: The feature check covers the whole group.
        unsafe { dispatch(rows, pi, values) }
    }
    #[cfg(target_arch = "aarch64")]
    dispatch(rows, pi, values)
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,popcnt"))]
fn dispatch(rows: RootReadout<'_>, pi: &mut [f64], values: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if rows.actions > 32
        && let Rule::EpsilonGreedy(e) = rows.rule
    {
        return match rows.actions {
            33..=48 => parallel_dots::<48>(rows, e, pi, values),
            49..=64 => parallel_dots::<64>(rows, e, pi, values),
            65..=96 => parallel_dots::<96>(rows, e, pi, values),
            97..=128 => parallel_dots::<128>(rows, e, pi, values),
            129..=192 => parallel_dots::<192>(rows, e, pi, values),
            // At this size the extra copies for a separate critic or
            // a dense policy outweigh interleaving four reductions.
            193..=256 if rows.critic.is_none() && pi.is_empty() => {
                interleaved::<256, true>(rows, e, pi, values).is_some()
            }
            _ => false,
        };
    }
    match rows.actions {
        8 => fixed::<8>(rows, pi, values),
        9..=16 => compact::<16>(rows, pi, values),
        17..=24 => compact::<24>(rows, pi, values),
        25..=32 => compact::<32>(rows, pi, values),
        #[cfg(target_arch = "aarch64")]
        33..=40 => compact::<40>(rows, pi, values),
        #[cfg(target_arch = "aarch64")]
        41..=48 => compact::<48>(rows, pi, values),
        #[cfg(target_arch = "aarch64")]
        49..=56 => compact::<56>(rows, pi, values),
        #[cfg(target_arch = "aarch64")]
        57..=64 => compact::<64>(rows, pi, values),
        _ => false,
    }
}

#[inline(always)]
fn fixed<const N: usize>(rows: RootReadout<'_>, policy: &mut [f64], values: &mut [f64]) -> bool {
    match rows.rule {
        Rule::Boltzmann(t) if N <= 32 => run::<N>(rows, policy, values, Mode::Soft(t)),
        Rule::Visits if N <= 32 && rows.visits.is_some() => {
            run::<N>(rows, policy, values, Mode::Counts)
        }
        rule if rule.is_greedy() => run::<N>(rows, policy, values, Mode::Peak),
        Rule::EpsilonGreedy(e) => {
            let masses = exploration::<N>(e);
            run::<N>(rows, policy, values, Mode::Explore(&masses))
        }
        _ => false,
    }
}

// Divide before the scan. Both denominators are in 1..=N.
fn exploration<const N: usize>(e: f64) -> [[f64; 2]; N] {
    std::array::from_fn(|i| {
        let count = (i + 1) as f64;
        [e / count, (1. - e) / count]
    })
}

enum Mode<'a> {
    Counts,
    Soft(f64),
    Explore(&'a [[f64; 2]]),
    Peak,
}

// Keep the rule and array widths constant inside each loop so the
// compiler can remove the unused scans, tails and boundary checks.
#[inline(always)]
fn run<const N: usize>(
    rows: RootReadout<'_>,
    policy: &mut [f64],
    values: &mut [f64],
    mode: Mode<'_>,
) -> bool {
    let mut critics = rows.critic.map(|v| v.as_chunks::<N>().0.iter());
    let mut masks = rows.eligible.map(|v| v.as_chunks::<N>().0.iter());
    let mut counts = rows.visits.map(|v| v.as_chunks::<N>().0.iter());
    let mut save = policy.as_chunks_mut::<N>().0.iter_mut();
    let mut scratch = [0.; N];
    for (row, dst) in rows.scores.as_chunks::<N>().0.iter().zip(values) {
        let y = critics
            .as_mut()
            .and_then(Iterator::next)
            .map(<[_; N]>::as_slice);
        let mask = masks.as_mut().and_then(Iterator::next);
        let flags = mask.map(<[_; N]>::as_slice);
        let result = match mode {
            Mode::Counts => {
                let Some(ns) = counts.as_mut().and_then(Iterator::next) else {
                    return false;
                };
                // A single near-zero dot product should not force a
                // restart of the whole group. Only restart on error
                // so the generic path can report the first bad row.
                let mut out = save.next().map(<[_; N]>::as_mut_slice);
                counts::try_row(row, y, ns, flags, out.as_deref_mut())
                    .or_else(|| counts::scalar(row, y, ns, flags, out).ok())
            }
            Mode::Soft(t) => softmax::wide(row, y, flags, t, save.next().unwrap_or(&mut scratch)),
            Mode::Explore(masses) => explore(row, y, flags, masses, &mut scratch, save.next()),
            Mode::Peak => peak(rows.rule, N, row, y, flags, &mut scratch, save.next()),
        };
        let Some(v) = result else {
            return false;
        };
        *dst = v;
    }
    true
}

// Reuse the same mask and extrema as the exponential policy. In the
// common case with one maximum, only that slot can affect the value.
#[inline(always)]
fn peak<const N: usize>(
    rule: Rule,
    width: usize,
    row: &[f64; N],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    scratch: &mut [f64; N],
    out: Option<&mut [f64; N]>,
) -> Option<f64> {
    let (_, best) = softmax::bounds(row, mask, scratch.as_chunks_mut::<8>().0, &mut [])?;
    if !best.is_finite() {
        return None;
    }
    if critic.is_some() || out.is_some() {
        let q = critic.unwrap_or(row);
        let mut valid = true;
        const { assert!(N <= u64::BITS as usize) };
        let mut winners = 0u64;
        let other = q.first_chunk::<N>()?;
        for (i, (&x, &y)) in scratch.iter().zip(other).enumerate() {
            valid &= (x == f64::NEG_INFINITY) | y.is_finite();
            winners |= u64::from(x == best) << i;
        }
        if !valid {
            return None;
        }
        if rule == Rule::Argmax || winners.is_power_of_two() {
            let slot = winners.trailing_zeros() as usize;
            if let Some(dest) = out {
                dest.fill(0.);
                *dest.get_mut(slot)? = 1.;
            }
            return q.get(slot).copied();
        }
        // Vector padding must not enlarge the scalar cancellation bound.
        let row = row.get(..width)?;
        let q = q.get(..width)?;
        let mask = mask.and_then(|m| m.get(..width));
        return if let Some(dest) = out {
            rule.write_targets_with(row, q, None, mask, dest.get_mut(..width)?)
                .ok()
        } else {
            rule.expected_masked(row, Some(q), None, mask).ok()
        };
    }
    if best == 0. {
        // Equal maxima may differ in the sign bit.
        return scratch.iter().copied().find(|&x| x == 0.);
    }
    Some(best)
}

// The same two positive masses as Rule::EpsilonGreedy. Construct
// each weight only once. A value-only call needs no policy scratch.
// Keep the ordered dot product, including its rounding at exact ties.
#[inline(always)]
fn explore<const N: usize>(
    q: &[f64; N],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    masses: &[[f64; 2]],
    scratch: &mut [f64; N],
    out: Option<&mut [f64; N]>,
) -> Option<f64> {
    let mut terms = [0.; N];
    let bounds = products(q, critic, mask, masses, scratch, out, &mut terms)?;
    finish::<N>(terms.into_iter().sum(), bounds)
}

#[inline(always)]
fn products<const N: usize>(
    q: &[f64; N],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    masses: &[[f64; 2]],
    scratch: &mut [f64; N],
    out: Option<&mut [f64; N]>,
    terms: &mut [f64; N],
) -> Option<(f64, f64)> {
    let (low, high) = softmax::bounds(q, mask, scratch.as_chunks_mut::<8>().0, &mut [])?;
    if !high.is_finite() {
        return None;
    }
    let active = mask.map_or(N, |m| {
        m.as_chunks::<8>()
            .0
            .iter()
            .map(|x| u64::from_ne_bytes(x.map(u8::from)).count_ones() as usize)
            .sum()
    });
    let ties = scratch.iter().filter(|&&x| x == high).count();
    let base = masses.get(active - 1)?[0];
    let top = base + masses.get(ties - 1)?[1];
    if base == 0. {
        return None;
    }
    let payoff = critic.unwrap_or(q).first_chunk::<N>()?;
    let (min, max) = if critic.is_some() {
        let mut temp = [0.; N];
        softmax::bounds(payoff, mask, temp.as_chunks_mut::<8>().0, &mut [])?
    } else {
        (low, high)
    };
    let constant = if min == max && min == 0. {
        // Every live action has positive mass. Preserve the first zero,
        // including its sign, before consuming the masked selector.
        Some(*payoff.get(scratch.iter().position(|&x| x != f64::NEG_INFINITY)?)?)
    } else {
        None
    };
    // Vectorize the products while keeping additions in action order.
    #[cfg(target_arch = "x86_64")]
    for ((x, &y), term) in scratch.iter_mut().zip(payoff).zip(terms) {
        let on = *x != f64::NEG_INFINITY;
        let p = if *x == high { top } else { base };
        *term = std::hint::select_unpredictable(on, p * y, 0.);
        if out.is_some() {
            *x = std::hint::select_unpredictable(on, p, 0.);
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: The AArch64 module requires NEON. All loads and
    // stores use a complete pair in disjoint arrays. N is a multiple of 8.
    unsafe {
        let zero = vdupq_n_f64(0.);
        let pad = vdupq_n_f64(f64::NEG_INFINITY);
        let best = vdupq_n_f64(high);
        let regular = vdupq_n_f64(base);
        let greedy = vdupq_n_f64(top);
        for ((xs, ys), dst) in scratch
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(payoff.as_chunks::<2>().0)
            .zip(terms.as_chunks_mut::<2>().0)
        {
            let x = vld1q_f64(xs.as_ptr());
            let y = if critic.is_some() {
                vld1q_f64(ys.as_ptr())
            } else {
                x
            };
            let masked = vceqq_f64(x, pad);
            let p = vbslq_f64(vceqq_f64(x, best), greedy, regular);
            vst1q_f64(dst.as_mut_ptr(), vbslq_f64(masked, zero, vmulq_f64(y, p)));
            if out.is_some() {
                vst1q_f64(xs.as_mut_ptr(), vbslq_f64(masked, zero, p));
            }
        }
    }
    if let Some(dest) = out {
        *dest = *scratch;
    }
    Some((min, constant.unwrap_or(max)))
}

fn finish<const N: usize>(value: f64, (min, max): (f64, f64)) -> Option<f64> {
    if min == max {
        return Some(max);
    }
    let peak = min.abs().max(max.abs());
    if !value.is_finite()
        || crate::kernel::rank::tiny(value.abs())
        || crate::kernel::rank::extreme(peak)
        || value.abs() <= peak * ((N + 16) as f64 * f64::EPSILON)
    {
        return None;
    }
    Some(value)
}

// Specialize the single-table expectation. It has no critic
// to copy or policy to materialize in the vector loop.
#[inline(always)]
fn parallel_dots<const N: usize>(
    rows: RootReadout<'_>,
    e: f64,
    policy: &mut [f64],
    values: &mut [f64],
) -> bool {
    if rows.critic.is_none() && policy.is_empty() {
        interleaved::<N, true>(rows, e, policy, values)
    } else {
        interleaved::<N, false>(rows, e, policy, values)
    }
    .is_some()
}

// Interleave independent rows. Each dot product still accumulates
// strictly left to right, with a separate rounding of every product.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn interleaved<const N: usize, const SOLO: bool>(
    rows: RootReadout<'_>,
    e: f64,
    policy: &mut [f64],
    values: &mut [f64],
) -> Option<()> {
    let masses = exploration::<N>(e);
    let n = rows.actions;
    let mut masks = rows.eligible.map(|v| v.chunks_exact(n));
    let mut inputs = rows.scores.chunks_exact(n);
    let mut critics = if SOLO {
        None
    } else {
        rows.critic.map(|v| v.chunks_exact(n))
    };
    let mut save = policy.chunks_exact_mut(n);
    let mut output = [0.; N];
    let mut payoffs = [0.; N];
    let mut scores = [0.; N];
    let mut flags = [false; N];
    let mut scratch = [0.; N];
    flags.get_mut(..n)?.fill(true);
    let mut bounds = [(0., 0.); 4];
    let mut terms = [[0.; N]; 4];
    for group in values.chunks_mut(4) {
        for (dst, limits) in terms.iter_mut().zip(&mut bounds).take(group.len()) {
            scores.get_mut(..n)?.copy_from_slice(inputs.next()?);
            if let Some(m) = masks.as_mut().and_then(Iterator::next) {
                flags.get_mut(..n)?.copy_from_slice(m);
            }
            let other = critics.as_mut().and_then(Iterator::next);
            if let Some(y) = other {
                payoffs.get_mut(..n)?.copy_from_slice(y);
            }
            let dest = if SOLO { None } else { save.next() };
            let out = dest.is_some().then_some(&mut output);
            *limits = products(
                &scores,
                other.map(|_| payoffs.as_slice()),
                Some(&flags),
                &masses,
                &mut scratch,
                out,
                dst,
            )?;
            if let Some(dest) = dest {
                dest.copy_from_slice(output.get(..n)?);
            }
        }
        let [a, b, c, d] = &terms;
        let mut sums = [-0.; 4];
        for ((&a, &b), (&c, &d)) in a.iter().zip(b).zip(c.iter().zip(d)) {
            let [w, x, y, z] = sums;
            sums = [w + a, x + b, y + c, z + d];
        }
        for ((dst, value), limits) in group.iter_mut().zip(sums).zip(bounds) {
            *dst = finish::<N>(value, limits)?;
        }
    }
    Some(())
}

// Pack irregular short rows into complete vectors with explicit
// ineligible padding. Only copy the input width back to the caller.
#[inline(always)]
fn compact<const N: usize>(rows: RootReadout<'_>, policy: &mut [f64], values: &mut [f64]) -> bool {
    // With one vector and a partial tail the generic loop spends
    // more time checking the optional columns than processing the
    // entries. Keep the original tail order, including cancellation.
    if N == 16 && rows.rule == Rule::Visits && rows.visits.is_some() {
        return match rows.actions {
            9 => run::<9>(rows, policy, values, Mode::Counts),
            10 => run::<10>(rows, policy, values, Mode::Counts),
            11 => run::<11>(rows, policy, values, Mode::Counts),
            12 => run::<12>(rows, policy, values, Mode::Counts),
            13 => run::<13>(rows, policy, values, Mode::Counts),
            14 => run::<14>(rows, policy, values, Mode::Counts),
            15 => run::<15>(rows, policy, values, Mode::Counts),
            _ => run::<16>(rows, policy, values, Mode::Counts),
        };
    }
    if N > 32
        && let Rule::EpsilonGreedy(e) = rows.rule
        && e > 0.
    {
        return parallel_dots::<N>(rows, e, policy, values);
    }
    if rows.actions == N {
        return fixed::<N>(rows, policy, values);
    }
    padded::<N>(rows, policy, values).is_some()
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn padded<const N: usize>(
    rows: RootReadout<'_>,
    policy: &mut [f64],
    values: &mut [f64],
) -> Option<()> {
    let n = rows.actions;
    let masses = match rows.rule {
        Rule::EpsilonGreedy(e) if e > 0. => Some(exploration::<N>(e)),
        rule if rule.is_greedy() && (rows.critic.is_some() || !policy.is_empty()) => None,
        _ => return None,
    };
    let mut critics = rows.critic.map(|v| v.chunks_exact(n));
    let mut masks = rows.eligible.map(|v| v.chunks_exact(n));
    let mut save = policy.chunks_exact_mut(n);
    let mut scores = [0.; N];
    let mut payoffs = [0.; N];
    let mut flags = [false; N];
    let mut scratch = [0.; N];
    let mut output = [0.; N];
    flags.get_mut(..n)?.fill(true);
    for (row, dst) in rows.scores.chunks_exact(n).zip(values) {
        scores.get_mut(..n)?.copy_from_slice(row);
        let other = critics.as_mut().and_then(Iterator::next);
        if let Some(y) = other {
            payoffs.get_mut(..n)?.copy_from_slice(y);
        }
        if let Some(m) = masks.as_mut().and_then(Iterator::next) {
            flags.get_mut(..n)?.copy_from_slice(m);
        }
        let y = other.map(|_| payoffs.as_slice());
        let dest = save.next();
        let out = dest.is_some().then_some(&mut output);
        *dst = match &masses {
            Some(m) => explore(&scores, y, Some(&flags), m, &mut scratch, out),
            None => peak(rows.rule, n, &scores, y, Some(&flags), &mut scratch, out),
        }?;
        if let Some(dest) = dest {
            dest.copy_from_slice(output.get(..n)?);
        }
    }
    Some(())
}
