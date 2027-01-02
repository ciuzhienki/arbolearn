//! Root halving, decision policies, and chance allocation.
use super::*;

#[path = "index.rs"]
mod index;
#[path = "tilt.rs"]
pub(super) mod tilt;

// Resolve the host constants before CubeCL expands the kernel.
const C_VISIT: Real = arbolearn::alloc::Sigma::DEFAULT.c_visit as Real;
const C_SCALE: Real = arbolearn::alloc::Sigma::DEFAULT.c_scale as Real;
const MIN_SPAN: Real = arbolearn::alloc::Sigma::MIN_SPAN as Real;

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn lowest() -> Real {
    -Real::MAX
}

// Round the nonnegative target before subtracting an integer count. Fusing the two operations changes ties (for example 0.3 * 5 - 1 compared to 0.1 * 5).
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn deficit(probability: Real, parent: Real, visits: Real) -> Real {
    (probability * parent).max(0.0) - visits
}

// status 1 is a live candidate and 2 is an eliminated initial candidate.
#[cfg_attr(feature = "cuda", cube)]
fn eligible(status: u32, final_play: bool) -> bool {
    status == 1 || (final_play && status == 2)
}

// Keep the numerator and denominator separate. Gumbel ranks multiply
// after normalizing each Q. Relative policy logits use the ratio once.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn factors(
    d: Dims,
    row: usize,
    scores: &[Real],
    lo: Real,
    hi: Real,
    most: u32,
) -> (Real, Real, Real) {
    if d.standard {
        let sigma = scores[row + (3 + 2 * d.a) * d.b];
        (scores[row], count_as_real(most).sqrt(), sigma)
    } else {
        // Establish the kernel precision before assigning a literal.
        // A standalone branch expression defaults to f64 in CubeCL.
        let mut units = one();
        if hi - lo > -lowest() {
            units = 0.5;
        }
        let span = (hi * units - lo * units).max(MIN_SPAN);
        (units, (C_VISIT + count_as_real(most)) * C_SCALE, span)
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn transform(
    d: Dims,
    row: usize,
    scores: &[Real],
    lo: Real,
    hi: Real,
    most: u32,
) -> (Real, Real) {
    let (units, numerator, divisor) = factors(d, row, scores, lo, hi, most);
    (units, numerator / divisor)
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn improve(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    out: &[u32],
    scores: &mut [Real],
    reals: &[Real],
    width: usize,
    final_play: bool,
) -> (usize, u32, Real) {
    let rank = width != 0;
    // UCT can discover a good move outside the model's positive
    // support. Read the final policy under a uniform reference.
    let uniform = final_play && d.rule == 1 && !rank;
    let player = tree[node + 2 * d.n] as usize;
    // For standardized ranking all tied unknowns share one score and the other actions never enter a range normalization. No completion is needed.
    let distribution = !rank || final_play;
    // Only initial candidates can have visits. A range transform or the final policy still needs every legal slot.
    let compact = !distribution && d.standard;
    let slots = if compact {
        width
    } else {
        action_span(d, tree, node)
    };
    // A full shortlist visits every action before its first cut.
    // Delay completion until a legal slot actually needs it. This
    // also covers a final read before the first round is complete.
    let mut missing = zero();
    let mut complete = compact;
    let mut most = 0u32;
    let mut tied = if final_play { 0u32 } else { u32::MAX };
    let mut lo = -lowest();
    let mut hi = lowest();
    let mut top = lowest();
    for i in 0..slots {
        let a = if compact {
            halving::candidate(d, row, out, slots, i)
        } else {
            i
        };
        let prior = backup::reference(prob(d, data, node, a), uniform);
        let child = link(d, tree, node, a);
        let count = visits(d, tree, node, a);
        most = most.max(count);
        if count == 0 && prior >= 0.0 && !complete {
            let (value, _) = backup::means(d, tree, data, node, player, true, false, uniform);
            missing = value;
            complete = true;
        }
        let q = if count > 0 {
            data[child + (1 + 2 * d.p + player) * d.n]
        } else {
            missing
        };
        scores[row + (3 + d.a + a) * d.b] = q;
        if prior >= 0.0 {
            lo = lo.min(q);
            hi = hi.max(q);
        }
        if prior > 0.0 {
            top = top.max(q);
            let status = out[row + (3 + d.a + a) * d.b];
            if rank && eligible(status, final_play) {
                tied = if final_play {
                    tied.max(count)
                } else {
                    tied.min(count)
                };
            }
        }
    }
    // Calibrate only the output. Keep even the last halving cut on the allocation scale.
    let strength = if final_play && d.standard {
        most.min(d.root_scale_limit)
    } else {
        most
    };
    let (units, numerator, divisor) = factors(d, row, &*scores, lo, hi, strength);
    let scale = numerator / divisor;
    let slope = scale * units;
    let mut total = zero();
    let mut least = zero();
    let mut winner = d.a;
    let mut best = lowest();
    let mut weight_at_best = lowest();
    for i in 0..slots {
        let a = if compact {
            halving::candidate(d, row, out, slots, i)
        } else {
            i
        };
        let prior = backup::reference(prob(d, data, node, a), uniform);
        let policy = row + (3 + a) * d.b;
        let slot = policy + d.a * d.b;
        let q = scores[slot] * units;
        let mut weight = zero();
        let mut score = lowest();
        if prior > 0.0 {
            if distribution {
                weight = tilt::weight(prior, (q - top * units) * scale);
            }
            if rank && eligible(out[slot], final_play) && visits(d, tree, node, a) == tied {
                let base = prior.ln() + halving::noise(d, row, reals, a);
                score = if d.standard {
                    halving::affine_score(slope, scores[slot], base)
                } else {
                    // The core ranks range-normalized Qs, rounding the
                    // nonnegative bonus before addition even on CUDA.
                    let normalized = (q - lo * units) / divisor;
                    base + (normalized * numerator).max(0.0)
                };
                if halving::prefers(
                    d,
                    row,
                    node,
                    tree,
                    data,
                    reals,
                    slope,
                    score,
                    prior,
                    a,
                    best,
                    weight_at_best,
                    winner,
                ) {
                    winner = a;
                    best = score;
                    weight_at_best = prior;
                }
            }
        }
        if distribution {
            scores[policy] = weight;
            least = least.min(weight);
            total += weight;
        }
        if rank {
            scores[slot] = score;
        }
    }
    // Only a row containing a gap needs its priors again.
    if tilt::mixed(least) {
        let first = node + (1 + 3 * d.p) * d.n;
        tilt::normalize(
            scores,
            row + 3 * d.b,
            d.b,
            slots,
            data,
            first,
            d.edges,
            uniform,
        );
        total = one();
    } else if final_play && total > 0. {
        for a in 0..slots {
            scores[row + (3 + a) * d.b] /= total;
        }
    }
    (winner, most, total)
}

#[cfg_attr(feature = "cuda", cube)]
fn better(x: Real, p: Real, best: Real, weight: Real) -> bool {
    x > best || (x == best && p > weight)
}

#[path = "tracking.rs"]
mod tracking;
pub(super) use tracking::allocate;

// Roots have no incoming edge. An interior node spent its first
// visit on its own prediction. Include the next allocation before
// rounding, even above the consecutive integer range of f32.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn next_count(d: Dims, row: usize, node: usize, tree: &[u32], visit: u32) -> u32 {
    if node == row {
        visit + 1u32
    } else {
        tree[node + 4 * d.n]
    }
}

// Allocate without a halving schedule. Callers check the root width
// before entering this path. Interior nodes always qualify.
// The CUDA compiler uses the general traversal. The host version can
// keep a whole short action row in registers, even in a CUDA build.
#[cfg(feature = "cuda")]
pub(super) mod allocate {
    pub(in super::super) use super::general::expand;
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn general(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    reals: &[Real],
    visit: u32,
) -> usize {
    let mut action = 0usize;
    let target = next_count(d, row, node, tree, visit);
    if d.a == 2 && d.rule == 0 {
        action = tracking::binary(d, row, node, tree, data, &*scores, target);
    } else if target == 1 {
        // Before any edge visit all completed values are identical. All rules break this first tie by prior, then input order.
        let mut best = lowest();
        for a in 0..action_span(d, tree, node) {
            let prior = prob(d, data, node, a);
            if prior > best {
                best = prior;
                action = a;
            }
        }
    } else if d.a > 1 {
        action = select(
            d, row, node, tree, data, &*out, scores, reals, false, target,
        );
    }
    action
}

#[cfg(test)]
#[path = "_tests/halving.rs"]
mod reference;
#[cfg(test)]
pub(super) use reference::choose;

#[cfg_attr(feature = "cuda", cube)]
fn select(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    out: &[u32],
    scores: &mut [Real],
    reals: &[Real],
    final_play: bool,
    target: u32,
) -> usize {
    let nature = tree[node + 3 * d.n] != 0;
    let parent = count_as_real(target);
    if !nature && !final_play && d.rule != 0 {
        index::explore(d, node, tree, data, reals, parent)
    } else {
        let (_, most, normalizer) = if nature {
            (d.a, 0u32, zero())
        } else {
            improve(
                d, row, node, tree, data, out, scores, reals, 0usize, final_play,
            )
        };
        let mut action = d.a;
        let mut best = lowest();
        let mut weight = lowest();
        for a in 0..action_span(d, tree, node) {
            let prior = prob(d, data, node, a);
            let count = visits(d, tree, node, a);
            let n = count_as_real(count);
            let loc = row + (3 + a) * d.b;
            let mut valid = prior >= 0.0;
            let mut x = prior;
            if nature {
                valid = prior > 0.0 && !final_play;
                x = deficit(prior, parent, n);
                if final_play {
                    scores[loc] = prior.max(0.0);
                }
            } else if final_play {
                if d.rule == 0 {
                    valid = valid && (most == 0 || count > 0);
                    x = scores[loc];
                } else {
                    valid = valid && count == most;
                }
            } else {
                let mut probability = scores[loc];
                if normalizer > 0.0 {
                    probability /= normalizer;
                }
                x = deficit(probability, parent, n);
            }
            if valid && better(x, prior, best, weight) {
                best = x;
                weight = prior;
                action = a;
            }
        }
        action
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn finish(
    d: Dims,
    row: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    params: &[u32],
    reals: &[Real],
) {
    // Failed rows report their status through the common decoder.
    // Neither partial estimates nor invalid transitions may be ranked.
    if out[row + d.b] == 0 {
        // Read every legal slot and include all initial candidates in
        // the recommendation, even after their prefix was compacted.
        let width = params[HEADER + row + 2 * d.b] as usize;
        let action = if width == 0 {
            select(d, row, row, tree, data, &*out, scores, reals, true, 1u32)
        } else {
            let (winner, _, _) =
                improve(d, row, row, tree, data, &*out, scores, reals, width, true);
            winner
        };
        if action < d.a {
            out[row] = action as u32 + 1;
        }
        // Once play is decided the shortlist flags are dead. Keep the actor next to the reported counts so one-step readouts need no tree.
        if d.depth <= 1 {
            out[row + (3 + d.a) * d.b] = tree[row + 2 * d.n];
        }
        let nature = tree[row + 3 * d.n] != 0;
        let mut legal = false;
        for a in 0..d.a {
            out[row + (3 + a) * d.b] = visits(d, tree, row, a);
            if prob(d, data, row, a) >= 0. {
                legal = true;
            }
        }
        let base = 3 + 2 * d.a;
        for p in 0..d.p {
            let (missing, value, conditional) = if nature {
                let (live, mean) = expectation::chance(d, tree, data, row, p);
                (live, live, mean)
            } else {
                let uniform = d.rule == 1 && width == 0;
                let (prior, empirical) = backup::means(d, tree, data, row, p, true, true, uniform);
                (prior, empirical, zero())
            };
            scores[row + (base + p) * d.b] = value;
            for a in 0..d.a {
                let prior = prob(d, data, row, a);
                let child = link(d, tree, row, a);
                let mut q = zero();
                if child != 0 {
                    q = data[child + (1 + 2 * d.p + p) * d.n];
                } else if prior >= 0.0 {
                    q = missing;
                }
                scores[row + (base + 2 * d.p + a * d.p + p) * d.b] = q;
            }
            let backed = if nature {
                conditional
            } else if legal {
                expectation::improved(d, row, &*out, &*scores, p)
            } else {
                data[row + (1 + p) * d.n]
            };
            scores[row + (base + d.p + p) * d.b] = backed;
        }
    }
}
