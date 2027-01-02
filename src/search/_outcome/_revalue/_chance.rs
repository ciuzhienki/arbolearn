//! Reuse exact outcomes even after their visit counters have been cleared.

use super::*;

pub(super) fn backup<A: Copy, U: Utility>(
    node: NodeView<'_, A, U>,
    children: &[Branch<A, U>],
    weights: &[f64],
    rule: ChanceBackup,
) -> Result<U, Error> {
    let sparse = node.touched_count() > children.len();
    let fixed = if sparse {
        node.touched_edges().filter(retained).count()
    } else {
        0
    };
    // The store sorts chance outcomes by descending probability.
    // A tiny missing probability can disappear from a sum near one.
    let covered = children.len() + fixed;
    if rule == ChanceBackup::Predicted && node.edge_at(covered).is_some_and(|e| e.prior > 0.) {
        if fixed == 0 && !weights.iter().any(|&w| w > 0.) {
            return Err(Error::NoVisits);
        }
        return completed(node, children);
    }
    if fixed == 0 {
        return _horizon::conditional(
            node,
            weights.iter().zip(children).map(|(&w, b)| (w, b.value)),
            None,
        )
        .ok_or(Error::NoVisits);
    }
    // Preserve first-touch order. Each visited child consumes one
    // result from the postorder fold. Proofs need no further traversal.
    _horizon::conditional(
        node,
        valued(node, children).map(|(e, value)| (e.prior, value)),
        None,
    )
    .ok_or(Error::NoVisits)
}

fn retained<A: Copy, U: Utility>(edge: &EdgeView<'_, A, U>) -> bool {
    edge.visits == 0 && edge.prior > 0. && edge.proof().is_some()
}

fn valued<'a, A: Copy, U: Utility>(
    node: NodeView<'a, A, U>,
    children: &[Branch<A, U>],
) -> impl Iterator<Item = (EdgeView<'a, A, U>, U)> + Clone {
    let mut visited = children.iter();
    node.touched_edges().filter_map(move |e| {
        if e.visits > 0 {
            visited.next().map(|b| (e, b.value))
        } else if retained(&e) {
            e.value().map(|q| (e, q))
        } else {
            None
        }
    })
}

fn completed<A: Copy, U: Utility>(
    node: NodeView<'_, A, U>,
    children: &[Branch<A, U>],
) -> Result<U, Error> {
    let prediction = node.evaluation().ok_or(Error::NoDecision)?;
    adjusted(prediction, || {
        valued(node, children).map(|(edge, value)| {
            let Some(child) = edge.child else {
                // For a path terminal the initial and final Q coincide.
                return Ok((edge.prior, value, value));
            };
            let initial = child
                .evaluation()
                .or_else(|| child.value())
                .ok_or(Error::NoDecision)?;
            let prior = edge
                .stored_backup()
                .ok_or(Error::NoDecision)?
                .apply(initial);
            if !root::finite(prior) {
                return Err(Error::NonFinite);
            }
            Ok((edge.prior, value, prior))
        })
    })
}
