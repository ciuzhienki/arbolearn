//! Back up every expanded node once in reverse order.

use super::*;

// The same reverse pass supplies scalar evidence, full action vectors, and joint training targets.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn interior(
    d: Dims,
    lane: usize,
    expanded: u32,
    tree: &[u32],
    frozen: &[f32],
    data: &mut [f64],
    own: Settings,
    others: Settings,
) -> u32 {
    let mut failure = 0u32;
    // At depth one backup stored the exact edge returns. There are no interior decisions and only the root has link storage.
    let slots = branches(d, lane);
    let nodes = if d.depth == 1 {
        // A short CPU block in a mixed schedule can finish at depth one
        // even though the whole forest needs interior backups.
        if slots.compact {
            for step in 0..expanded as usize {
                let child = node_at(d, tree, lane, step + 1);
                for p in 0..d.p {
                    data[payoff(slots, child, p)] = frozen[child + (1 + 2 * d.p + p) * d.n] as f64;
                }
            }
        }
        0usize
    } else {
        expanded as usize
    };
    let empirical = own.mode & 128u32 != 0;
    // Both roles share the horizon, even when just one uses Elite.
    // See targets::mode::tree_parameters for the two encodings.
    let horizon = if own.mode & 7u32 == 3u32 {
        own.parameter as u32
    } else {
        own.k
    };
    let limited = horizon != 0 && horizon < nodes as u32;
    if limited {
        depths(d, slots, lane, nodes, tree, data);
    }
    for step in 0..nodes {
        let node = node_at(d, tree, lane, expanded as usize - step);
        let depth = if limited {
            data[payoff(slots, node, 0)]
        } else {
            0.0_f64
        };
        if depth <= horizon as f64 {
            let boundary = limited && depth == horizon as f64;
            // The same actor can make consecutive decisions. Resolve roles
            // from the stored player, keeping chance independent of turn order.
            let other = tree[node + 3 * d.n] == 0 && tree[node + 2 * d.n] != tree[lane + 2 * d.n];
            let mode = if other { others.mode } else { own.mode };
            let parameter = if other {
                others.parameter
            } else {
                own.parameter
            };
            let k = if other { others.k } else { own.k };
            let trace_decay = if other {
                others.trace_decay
            } else {
                own.trace_decay
            };
            let prior_limit = if other {
                others.prior_limit
            } else {
                own.prior_limit
            };
            let mut mass = 0.0_f64;
            let mut point = 0usize;
            let mut amount = 0.0_f64;
            let mut doubled = false;
            // A single visit cannot have expanded children.
            if !boundary && node < d.edges && tree[node + 4 * d.n] > 1 && tree[node + 5 * d.n] != 0
            {
                let chance = tree[node + 3 * d.n] != 0;
                let tilted = !chance && mode & 7u32 >= 5u32;
                if chance || tilted {
                    // Each lane owns its root scratch row. Copy chance
                    // probabilities including missing outcomes for completion.
                    let start = weights_start(slots, node);
                    for a in 0..d.a {
                        let source = node + (1 + 3 * d.p) * d.n + a * d.edges;
                        data[start + a * slots.stride] = original(d, &*data, frozen, source);
                    }
                }
                if tilted {
                    let updated =
                        prior::assign(slots, node, tree, data, mode, parameter, prior_limit);
                    mass = updated.mass;
                    amount = updated.amount;
                    doubled = updated.doubled;
                    if mass == -2. {
                        failure = 3;
                        break;
                    }
                } else {
                    let (sum, child) =
                        weights(slots, tree, data, node, mode & 7u32, parameter, k, false);
                    mass = sum;
                    point = child;
                }
                if mass < 0. {
                    failure = 1;
                    break;
                }
            }
            let choice = prior::Choice {
                mass,
                point,
                amount,
                doubled,
                transfer: mode & 7u32 == 7u32,
                counted: mode & 7u32 == 0 && tree[node + 3 * d.n] == 0,
            };
            let (keep, complete, reversed, fraction) = completion::mixture(
                d,
                slots,
                tree,
                frozen,
                &*data,
                node,
                choice,
                mode,
                trace_decay,
            );
            for p in 0..d.p {
                let v = if complete {
                    completion::corrected(d, slots, tree, frozen, &*data, node, p)
                } else if mass > 0. && !keep {
                    let backed = prior::backup(slots, tree, &*data, node, p, choice);
                    // Chance only resolves the preceding action. Spend one trace factor per decision.
                    if empirical {
                        let estimate = original(d, &*data, frozen, node + (1 + p) * d.n);
                        let visits = tree[node + 4 * d.n] - 1;
                        expectation::with_prediction(estimate, backed, visits)
                    } else if fraction < 1. {
                        let estimate = original(d, &*data, frozen, node + (1 + p) * d.n);
                        if reversed {
                            interpolate(backed, estimate, fraction, f64::MAX)
                        } else {
                            interpolate(estimate, backed, fraction, f64::MAX)
                        }
                    } else {
                        backed
                    }
                } else {
                    original(d, &*data, frozen, node + (1 + p) * d.n)
                };
                let r = original(d, &*data, frozen, node + (1 + d.p + p) * d.n);
                // A direct root prediction must tie its one-visit counterpart.
                // For an expanded node the frozen mean may already have changed.
                // Reconstruct its first sample at the original search precision.
                // Keep unrounded deltas below the root for chance completion.
                let direct = slots.compact && tree[node + d.n] as usize == lane;
                let value = if direct && mass == 0. && !boundary {
                    frozen[node + (1 + 2 * d.p + p) * d.n] as f64
                } else if direct && v == original(d, &*data, frozen, node + (1 + p) * d.n) {
                    // A zero chance correction and an unchanged decision backup
                    // can also reproduce the prediction, independently per player.
                    let reward = frozen[node + (1 + d.p + p) * d.n];
                    let estimate = frozen[node + (1 + p) * d.n];
                    single::fused32(frozen[node], estimate, reward) as f64
                } else {
                    backup::fused(original(d, &*data, frozen, node), v, r)
                };
                let valid = value.abs() <= f64::MAX;
                if !valid {
                    failure = 2;
                }
                data[payoff(slots, node, p)] = value;
            }
        }
        if failure != 0 {
            break;
        }
    }
    failure
}

// Use the acting player's probabilities once, then average every coordinate with that same distribution.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn targets(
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
    root_mode: u32,
    root_parameter: f64,
    root_k: u32,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    let d = dims(params);
    let policy_rule = settings(mode, parameter, k, trace_decay, prior_limit);
    let failure = interior(
        d,
        lane,
        expanded,
        tree,
        frozen,
        data,
        policy_rule,
        policy_rule,
    );
    if failure == 0 {
        read(
            branches(d, lane),
            lane,
            tree,
            data,
            root_mode,
            root_parameter,
            root_k,
            request,
            policy,
            value,
        )
    } else {
        failure
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn read(
    d: Layout,
    lane: usize,
    tree: &[u32],
    data: &mut [f64],
    root_mode: u32,
    root_parameter: f64,
    root_k: u32,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    let (mass, _) = weights(d, tree, data, lane, root_mode, root_parameter, root_k, true);
    finish(
        d,
        lane,
        tree,
        &*data,
        prior::ordinary(mass, root_mode == 0),
        request,
        policy,
        value,
    )
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn finish(
    d: Layout,
    lane: usize,
    tree: &[u32],
    data: &[f64],
    choice: prior::Choice,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    let mut failure = 0u32;
    let mass = choice.mass;
    if mass <= 0. {
        failure = 1;
    } else {
        // Full reads write labels and V. Queries write a sampling probability
        // and [V, Q]. The action count requests a bootstrap with no action.
        let mut offset = lane * d.p;
        if request == u32::MAX {
            // A dense replay snapshot also saves the price per decision.
            // Keep the V matrix contiguous for training and export.
            if value.len() > d.lanes * d.p {
                let extra = d.lanes * d.p + 4 * lane;
                value[extra] = decision_actor(d, tree, lane) as f64;
                value[extra + 1] = choice.amount;
                value[extra + 2] = if choice.doubled { 1. } else { 0. };
                value[extra + 3] = if choice.transfer { 1. } else { 0. };
            }
            for a in 0..d.a {
                let mut w = 0.0_f64;
                if edge(d, tree, lane, a) != 0 {
                    w = weight(d, data, lane, a) / mass;
                }
                policy[lane * d.a + a] = w;
            }
        } else {
            offset *= 2;
            let a = request as usize;
            let mut child = 0usize;
            if a < d.a {
                child = edge(d, tree, lane, a);
                if child == 0 {
                    failure = 3;
                }
            }
            let probability = if child == 0 {
                0.0_f64
            } else {
                // Match Selection::Sample on the rounded labels. Scaling the
                // raw weights directly can change a replay ratio by one ulp.
                let mut peak = 0.0_f64;
                for i in 0..d.a {
                    if edge(d, tree, lane, i) != 0 {
                        peak = peak.max(weight(d, data, lane, i));
                    }
                }
                let scale = peak / mass;
                let mut total = 0.0_f64;
                for i in 0..d.a {
                    if edge(d, tree, lane, i) != 0 {
                        total += (weight(d, data, lane, i) / mass) / scale;
                    }
                }
                ((weight(d, data, lane, a) / mass) / scale) / total
            };
            // Include the root charge even on state-only queries. The
            // bootstrap baseline already includes it.
            if policy.len() > d.lanes {
                let start = 4 * lane;
                policy[start] = probability;
                policy[start + 1] = decision_actor(d, tree, lane) as f64;
                policy[start + 2] = choice.amount;
                policy[start + 3] = if choice.doubled { 1. } else { 0. };
            } else {
                policy[lane] = probability;
            }
            for p in 0..d.p {
                value[offset + d.p + p] = if child == 0 {
                    0.
                } else {
                    data[payoff(d, child, p)]
                };
            }
        }
        for p in 0..d.p {
            let v = prior::backup(d, tree, data, lane, p, choice);
            let valid = v.abs() <= f64::MAX;
            if !valid {
                failure = 2;
            }
            value[offset + p] = v;
        }
    }
    failure
}

// Validated decision rows only. No interior policy can affect a one-step search.
#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn reported(
    rows: usize,
    actions: usize,
    players: usize,
    row: usize,
    result: &[u32],
    scores: &mut [f64],
    mode: u32,
    parameter: f64,
    k: u32,
    request: u32,
    policy: &mut [f64],
    value: &mut [f64],
) -> u32 {
    read(
        report_layout(rows, actions, players),
        row,
        result,
        scores,
        mode,
        parameter,
        k,
        request,
        policy,
        value,
    )
}

#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn report_layout(rows: usize, actions: usize, players: usize) -> Layout {
    super::layout::columns(rows, actions, players, false)
}

// Write one coordinate at the root, or every coordinate when player == d.p. Keep all players below the root for subsequent decisions.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn row(
    params: &[u32],
    lane: usize,
    expanded: u32,
    tree: &[u32],
    frozen: &[f32],
    data: &mut [f64],
    player: usize,
    own: Settings,
    others: Settings,
    scores: &mut [f64],
) -> u32 {
    let d = dims(params);
    let failure = interior(d, lane, expanded, tree, frozen, data, own, others);
    let slots = branches(d, lane);
    for a in 0..d.a {
        let child = link(d, tree, lane, a);
        if child != 0 {
            let offset = lane * d.a + a;
            if player == d.p {
                for p in 0..d.p {
                    scores[offset * d.p + p] = data[payoff(slots, child, p)];
                }
            } else {
                scores[offset] = data[payoff(slots, child, player)];
            }
        } else if player == d.p {
            // The full-vector CUDA output starts without an initial gather.
            for p in 0..d.p {
                scores[(lane * d.a + a) * d.p + p] = 0.;
            }
        }
    }
    failure
}

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn update(
    params: &[u32],
    tree: &[u32],
    frozen: &[f32],
    data: &mut [f64],
    result: &[u32],
    status: &mut [u32],
    pass: u32,
    player: usize,
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
    other_mode: u32,
    other_parameter: f64,
    other_k: u32,
    other_trace_decay: f64,
    other_prior_limit: f64,
    scores: &mut [f64],
) {
    let b = params[0] as usize;
    let lane = crate::kernel::rows::row(b);
    if lane < b {
        let eligible = status[lane];
        // A ranked read keeps the gather result and each lane's first
        // failing pass separately. Single projections reuse the gather word.
        let mut failed = false;
        if pass != 0 {
            failed = status[b + lane] != 0;
        }
        if !failed && eligible > 0 && eligible <= params[1] {
            let expanded = result[lane + 2 * b];
            let code = row(
                params,
                lane,
                expanded,
                tree,
                frozen,
                data,
                player,
                settings(mode, parameter, k, trace_decay, prior_limit),
                settings(
                    other_mode,
                    other_parameter,
                    other_k,
                    other_trace_decay,
                    other_prior_limit,
                ),
                scores,
            );
            if pass != 0 {
                if code != 0 {
                    // The low two bits hold the same code as the CPU pass.
                    status[b + lane] = pass | code;
                }
            } else if code != 0 {
                status[lane] = projection_status(eligible, code);
            }
        }
    }
}
