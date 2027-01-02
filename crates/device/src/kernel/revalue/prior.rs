//! Shared CPU and CUDA branch projection with an optional KL constraint.
//! Only visited edges participate. The search tree supplies Q and the actor.
//! The reference is the model prior or an explicit root distribution.

// CubeCL uses scalar comparisons inside device loops.
#![allow(clippy::manual_range_contains)]

use super::*;

mod forward;
mod reverse;

#[cfg(feature = "cuda")]
#[cube]
pub(crate) fn prior_reported(
    rows: usize,
    actions: usize,
    players: usize,
    row: usize,
    result: &[u32],
    scores: &mut [f64],
    priors: &[f64],
    objective: u32,
    beta: f64,
    cap: f64,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    read(
        pass::report_layout(rows, actions, players),
        row,
        result,
        scores,
        priors,
        objective,
        beta,
        cap,
        request,
        policy,
        value,
    )
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn prior_targets(
    params: &[u32],
    lane: usize,
    expanded: u32,
    tree: &[u32],
    frozen: &[f32],
    data: &mut [f64],
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
    priors: &[f64],
    objective: u32,
    beta: f64,
    cap: f64,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    let d = dims(params);
    let rule = settings(mode, parameter, k, trace_decay, prior_limit);
    let failure = pass::interior(d, lane, expanded, tree, frozen, data, rule, rule);
    if failure == 0 {
        read(
            branches(d, lane),
            lane,
            tree,
            data,
            priors,
            objective,
            beta,
            cap,
            request,
            policy,
            value,
        )
    } else {
        failure
    }
}

// Same positive relative-entropy terms as arbolearn::root::policy_loss.
#[cfg_attr(feature = "cuda", cube)]
fn contribution(raw: f64, largest: f64, scaled: f64, p: f64) -> f64 {
    let q = (raw / largest) / scaled;
    let mut term = q;
    if p > 0. {
        let delta = p - q;
        term = if delta.abs() <= 0.125 * q {
            // As in root::policy_loss, combine the linear terms before rounding to resolve changes near machine precision.
            let t = delta / (p + q);
            let r = t * t;
            let a = 1.0_f64 / 11. + r / 13.;
            let b = 1.0_f64 / 7. + r * (1.0_f64 / 9. + r * a);
            let c = 1.0_f64 / 3. + r * (1.0_f64 / 5. + r * b);
            t * (delta + 2. * p * r * c)
        } else {
            let ratio = if delta.abs() <= 0.5 * q {
                log_near_one(delta / q)
            } else if q >= f64::MIN_POSITIVE {
                (p / q).ln()
            } else {
                p.ln() + (largest.ln() + scaled.ln()) - raw.ln()
            };
            (p * ratio - delta).max(0.)
        };
    }
    term
}

fn log_near_one(x: f64) -> f64 {
    x.ln_1p()
}

#[cfg(feature = "cuda")]
mod log_near_one {
    use cubecl::prelude::*;
    // Restore the rounding lost in 1+x before evaluating log(1+x).
    #[cube]
    pub(super) fn corrected(x: f64) -> f64 {
        let u = 1.0_f64 + x;
        if u == 1. { x } else { u.ln() * (x / (u - 1.)) }
    }
    pub(super) use corrected::expand;
}

// Weighting::for_tree checks the parameters on the host. The report checks and the reverse pass validate visited Q before reaching here.
#[cfg_attr(feature = "cuda", cube)]
fn read(
    d: Layout,
    lane: usize,
    tree: &[u32],
    data: &mut [f64],
    priors: &[f64],
    objective: u32,
    beta: f64,
    cap: f64,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    let start = weights_start(d, lane);
    for a in 0..d.a {
        data[start + a * d.stride] = priors[lane * d.a + a];
    }
    let choice = assign(d, lane, tree, data, objective, beta, cap);
    if choice.mass == -2. {
        3u32
    } else {
        pass::finish(d, lane, tree, &*data, choice, request, policy, value)
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn gap(q: f64, top: f64, beta: f64) -> f64 {
    let diff = q - top;
    if diff.abs() > f64::MAX {
        beta * q - beta * top
    } else {
        beta * diff
    }
}

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(super) struct Choice {
    pub mass: f64,
    pub point: usize,
    pub amount: f64,
    pub doubled: bool,
    pub transfer: bool,
    pub counted: bool,
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn ordinary(mass: f64, counted: bool) -> Choice {
    Choice {
        mass,
        point: 0,
        amount: 0.,
        doubled: false,
        transfer: false,
        counted,
    }
}

// Mirror arbolearn::root::PriorUpdate::cost, including the small-beta bound and accounting in half units if the cost alone would overflow.
#[cfg_attr(feature = "cuda", cube)]
fn priced(
    mass: f64,
    beta: f64,
    kl: f64,
    lo: f64,
    hi: f64,
    transfer: bool,
    reciprocal: bool,
) -> Choice {
    let half = if hi - lo <= f64::MAX {
        0.5 * (hi - lo)
    } else {
        0.5 * hi - 0.5 * lo
    };
    let factor = if reciprocal {
        f64::min(beta * half, 1.) * 2.
    } else {
        f64::min(beta * half, 4.) * 0.5
    };
    let cost = f64::min(kl / beta, factor * half);
    let doubled = cost > f64::MAX;
    let amount = if doubled {
        f64::min((0.5 * kl) / beta, 0.5 * factor * half)
    } else {
        cost
    };
    Choice {
        mass,
        point: 0,
        amount,
        doubled,
        transfer,
        counted: false,
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
pub(super) fn backup(
    d: Layout,
    tree: &[u32],
    data: &[f64],
    node: usize,
    player: usize,
    choice: Choice,
) -> f64 {
    // expected restores the first supported value for constant payoffs,
    // including the sign of zero. With a point mass this is exactly Q.
    let raw = if choice.point != 0 {
        data[payoff(d, choice.point, player)]
    } else {
        expected(d, tree, data, node, player, choice.mass, choice.counted)
    };
    let mut result = raw;
    if choice.amount > 0. {
        let actor = decision_actor(d, tree, node) == player;
        if actor || choice.transfer {
            let change = if actor { -choice.amount } else { choice.amount };
            result = if choice.doubled {
                2. * (0.5 * raw + change)
            } else {
                raw + change
            };
        }
    }
    result
}

// Keep the input weights intact until the final temperature is known.
// Zero leaves a frontier prediction intact. A negative mass flags an invalid prior (-1) or an empty conditional distribution (-2).
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn assign(
    d: Layout,
    lane: usize,
    tree: &[u32],
    data: &mut [f64],
    objective: u32,
    beta: f64,
    cap: f64,
) -> Choice {
    let reciprocal = objective & 32u32 != 0;
    let kind = objective & 7u32;
    let mut low = -policy::lowest();
    let mut divergence = 0.0_f64;
    let actor = decision_actor(d, tree, lane);
    let start = weights_start(d, lane);
    let mut top = policy::lowest();
    let mut largest = 0.0_f64;
    let mut smallest = -policy::lowest();
    let mut wide = false;
    let mut seen = false;
    let mut mass = 0.0_f64;
    for a in 0..d.a {
        let child = edge(d, tree, lane, a);
        if child != 0 {
            seen = true;
            let raw = data[start + a * d.stride];
            let valid = raw >= 0. && raw <= f64::MAX;
            if !valid {
                mass = -1.;
            } else if raw > 0. {
                let score = data[payoff(d, child, actor)];
                top = top.max(score);
                low = low.min(score);
                largest = largest.max(raw);
                smallest = smallest.min(raw);
                wide = wide || raw < 1.401298464324817e-45 || raw > 3.4028234663852886e38;
            }
        }
    }
    if seen && mass == 0. && largest == 0. {
        mass = -2.;
    }
    let charge = kind >= 6u32 && cap != 0. && beta > 0. && low < top;
    if seen && mass == 0. {
        let mut scaled = 0.0_f64;
        if reciprocal || charge || (cap > 0. && beta > 0.) {
            for a in 0..d.a {
                if edge(d, tree, lane, a) != 0 {
                    scaled += data[start + a * d.stride] / largest;
                }
            }
        }
        // A negative cap denotes an unconstrained update. Otherwise match PriorUpdate::write, retaining the original beta for pricing.
        let mut lower = rank::key(0.);
        let mut upper = rank::key(beta);
        let mut x = if cap == 0. { lower } else { upper };
        let mut previous = 0.0_f64;
        let mut height = 0.0_f64;
        let mut attempts = 0u32;
        // As in root::_prior::limit::capped_beta, 16 binary64 epsilons scaled by the target. A cap of zero or less commits immediately.
        let target = cap.max(0.0).sqrt();
        let margin = (3.552713678800501e-15_f64 / target.clamp(0.001, 1.0)).min(5e-13);
        // One endpoint, 16 interpolations, at most 63 bisections, one commit.
        for _step in 0..81u32 {
            let commit = cap <= 0. || x == lower;
            let b = rank::score(x);
            let pivot = forward::center(d, tree, &*data, lane, actor, top, b, wide && !reciprocal);
            let projection = reverse::Projection {
                beta: b,
                top,
                largest,
                scaled,
                logs: reciprocal
                    && b > 0.
                    && low < top
                    && ((smallest / largest) / scaled < f64::MIN_POSITIVE
                        || gap(low, top, b) < -f64::MAX),
            };
            let offset = if reciprocal {
                reverse::solve(d, tree, &*data, lane, actor, projection)
            } else {
                0.0_f64
            };
            mass = 0.;
            for a in 0..d.a {
                let child = edge(d, tree, lane, a);
                if child != 0 {
                    let i = start + a * d.stride;
                    let q = data[payoff(d, child, actor)];
                    let w = if reciprocal {
                        reverse::weight(projection, data[i], q, offset)
                    } else {
                        forward::weight(pivot, data[i], q, b)
                    };
                    mass += w;
                    if commit && !charge {
                        data[i] = w;
                    }
                }
            }
            if commit && !charge {
                break;
            }
            // A soft read needs the original reference until the final probability in this pass, even without a KL constraint.
            let mut kl = 0.0_f64;
            for a in 0..d.a {
                let child = edge(d, tree, lane, a);
                if child != 0 {
                    let raw = data[start + a * d.stride];
                    let q = data[payoff(d, child, actor)];
                    let w = if reciprocal {
                        reverse::weight(projection, raw, q, offset)
                    } else {
                        forward::weight(pivot, raw, q, b)
                    };
                    kl += if reciprocal {
                        contribution(w / mass, 1., 1., (raw / largest) / scaled)
                    } else {
                        contribution(raw, largest, scaled, w / mass)
                    };
                    if commit {
                        data[start + a * d.stride] = w;
                    }
                }
            }
            if commit {
                divergence = kl;
                break;
            }
            if kl <= cap {
                lower = x;
            } else {
                upper = x;
            }
            let lo = rank::score(lower);
            let hi = rank::score(upper);
            if upper - lower <= 1 || hi <= lo * (1. + 2. * margin) || kl == cap {
                x = lower;
            } else {
                // Near zero sqrt(KL) is locally linear. Fall back to the midpoint in ordered bits when the secant leaves the bracket.
                x = lower + (upper - lower) / 2;
                if attempts < 16u32 {
                    let y = kl.sqrt();
                    let mut next = b;
                    if height != y {
                        next = b + (b - previous) * ((target - y) / (y - height));
                        // When subtraction rounds away the last correction, try to certify a narrow bracket on the opposite side.
                        if (next - b).abs() <= margin * b {
                            next = if kl > cap {
                                b * (1. - margin)
                            } else {
                                b * (1. + margin)
                            };
                        }
                    }
                    // Step across a rounding plateau, as in root::PriorUpdate.
                    if (target - y).abs() <= f64::EPSILON && (target - height).abs() <= f64::EPSILON
                    {
                        let step = (f64::EPSILON / target.max(f64::MIN_POSITIVE)).min(0.125);
                        if step > margin {
                            // Once inside the rounding interval the slope is unreliable.
                            // Halve the bracket until the original precision is met.
                            next = if hi - lo <= 2. * step * b {
                                b
                            } else if kl > cap {
                                b * (1. - step)
                            } else {
                                b * (1. + step)
                            };
                        }
                    }
                    if next > lo && next < hi {
                        x = rank::key(next);
                        attempts += 1;
                    }
                    previous = b;
                    height = y;
                }
            }
        }
    }
    let mut amount = 0.0_f64;
    let mut doubled = false;
    if charge {
        let fee = priced(mass, beta, divergence, low, top, kind == 7u32, reciprocal);
        amount = fee.amount;
        doubled = fee.doubled;
    }
    Choice {
        mass,
        point: 0,
        amount,
        doubled,
        transfer: kind == 7u32,
        counted: false,
    }
}

#[test]
fn near_equal_contributions_remain_quadratic_in_either_direction() {
    for gap in [3., -5., 17.] {
        let x = gap * f64::EPSILON;
        for q in [1., 0.5, 0.125] {
            let got = contribution(q, 1., 1., q * (1. + x));
            let want = q * x * x * (0.5 - x / 6.);
            assert!((got - want).abs() <= want * 4. * f64::EPSILON);
        }
    }
}
