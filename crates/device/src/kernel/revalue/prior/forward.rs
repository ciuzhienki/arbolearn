//! KL(policy || prior) on the visited actions of a frozen node.
//! Match the two-term centering in `arbolearn::root`, including on CUDA.

use super::*;

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(super) struct Pivot {
    // A zero reference selects the direct product for f32-range priors.
    pub prior: f64,
    pub value: f64,
    pub peak: f64,
}

#[cfg_attr(feature = "cuda", cube)]
fn relative_log(raw: f64, reference: f64) -> f64 {
    let lo = raw.min(reference);
    let hi = raw.max(reference);
    let mut log = 0.0_f64;
    if lo < hi {
        if lo >= hi * 0.5 {
            log = log_near_one((lo - hi) / hi);
        } else {
            let ratio = lo / hi;
            log = if ratio >= f64::MIN_POSITIVE {
                ratio.ln()
            } else {
                lo.ln() - hi.ln()
            };
        }
        if raw > reference {
            log = -log;
        }
    }
    log
}

// The first pass needs only an approximate winner. Subtracting two large
// logs can erase even the winning margin. Center the log priors and
// returns at the same action before comparing them again. No per-action
// scratch is needed, even during a temperature search.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn center(
    d: Layout,
    tree: &[u32],
    data: &[f64],
    lane: usize,
    actor: usize,
    top: f64,
    beta: f64,
    wide: bool,
) -> Pivot {
    let start = weights_start(d, lane);
    let mut best = policy::lowest();
    let mut prior = 0.0_f64;
    let mut value = top;
    let mut peak = 0.0_f64;
    if wide {
        for a in 0..d.a {
            let child = edge(d, tree, lane, a);
            let raw = data[start + a * d.stride];
            if child != 0 && raw > 0. {
                let q = data[payoff(d, child, actor)];
                let candidate = raw.ln() + gap(q, top, beta);
                if candidate > best || (candidate == best && raw > prior) {
                    best = candidate;
                    prior = raw;
                    value = q;
                }
            }
        }
        for a in 0..d.a {
            let child = edge(d, tree, lane, a);
            let raw = data[start + a * d.stride];
            if child != 0 && raw > 0. {
                let q = data[payoff(d, child, actor)];
                peak = peak.max(relative_log(raw, prior) + gap(q, value, beta));
            }
        }
    }
    Pivot { prior, value, peak }
}

// For f32-range priors, a shared power of two keeps the winning mass at least 2^363 and the sum below 2^704. A large prior can rescue even an exponential that would round to zero.
const LIFT: f64 = f64::from_bits((1023 + 512) << 52);
const LOG_NORMAL: f64 = -1022. * std::f64::consts::LN_2;

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn weight(pivot: Pivot, raw: f64, score: f64, beta: f64) -> f64 {
    let delta = gap(score, pivot.value, beta);
    if raw == 0. {
        0.0_f64
    } else if pivot.prior > 0. {
        // As in root::improve_wide, avoid round-tripping small normal
        // ratios through a log. Keep the log for compensating extremes.
        let shift = delta - pivot.peak;
        let ratio = raw / pivot.prior;
        if shift == 0. {
            ratio
        } else if ratio >= f64::MIN_POSITIVE
            && ratio <= f64::MAX
            && (ratio < 0.5 || ratio >= 2.)
            && shift.abs() <= -LOG_NORMAL
        {
            ratio * shift.exp()
        } else {
            (relative_log(raw, pivot.prior) + delta - pivot.peak).exp()
        }
    } else if delta >= LOG_NORMAL {
        raw * (delta.exp() * LIFT)
    } else {
        let half = (delta * 0.5).exp();
        raw * ((half * LIFT) * half)
    }
}
