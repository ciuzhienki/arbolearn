//! Refresh the selected action at each sampled replay start. Each
//! successor can be shared by several paths of different lengths.

use super::{
    ActionEstimate, ActionEvaluator, ActionQuery, Continuation, Error, Lambda, TraceConfig,
    TraceError, Transition, Utility, continuation, discount, evaluate, finite, missing,
};
use crate::rl::{_replay::visit_windows, Sequence, returns::ReturnPlan};
use crate::root::policy_mean;
use crate::utility::Backup;
use std::num::NonZeroUsize;

#[cfg(test)]
mod _tests;

struct Edge<U> {
    backup: Backup<U>,
    next: Option<ActionEstimate<U>>,
    behavior: Option<f64>,
}

/// Compute one action return per sampled start with a table, a frozen
/// network, or MCTS. Pass the batch from
/// [`crate::rl::training::ReplayTrainer::update_sequences`] or the
/// `sample.row` windows from the priority sampler. The corresponding
/// training rows are [`Sequence::first_step`], in draw order.
///
/// Every window follows its own recorded path. An internal successor
/// uses Tree Backup when `behavior` returns `None` and Retrace with
/// the actual recorded probability otherwise. A live final step
/// bootstraps from the target value. Termination and zero effective
/// discount stop the path. With `lambda = 0` only the first edge is used.
/// Neither history nor actions after the cutoff generate queries.
/// An interrupted option counts as one decision. Use the same per-step
/// gamma as during option execution. A time limit ends the window and
/// uses its final observation for any live bootstrap.
///
/// Each distinct live edge at logical replay index `i` requests its
/// successor once with seed `config.seed + i`, wrapping on overflow.
/// If a longer window also needs the recorded action at that successor,
/// shorter windows share the same value. Keep the target policy fixed
/// and use a consistent value with and without a queried action.
/// Different windows may have different lengths and duplicate starts.
/// For fitted depths use [`ReturnPlan::reanalyze_starts`].
///
/// For `B` draws covering `U` distinct edges and `S` edges counting
/// repeats, work outside inference is `O(B log B + S)` and scratch space
/// is `O(B + U)`. The batch limit bounds simultaneous teacher queries.
///
/// # Errors
///
/// Rejects windows from different buffers, invalid inputs, failed
/// inference or incorrect prediction counts. Returns no partial batch.
pub fn reanalyze_starts<O, A, U: Utility, I, P: ActionEvaluator<O, A, U> + ?Sized>(
    windows: &[&Sequence<'_, Transition<O, A, U, I>>],
    target: &mut P,
    config: TraceConfig,
    behavior: impl Fn(&I) -> Option<f64>,
) -> Result<Vec<U>, TraceError<P::Error>> {
    let depth = if config.lambda == 0. { 1 } else { usize::MAX };
    refresh(windows, target, config, behavior, &[(depth, 1.)])
}

impl ReturnPlan {
    /// Apply this frozen mixture to sampled replay starts, in draw order.
    /// Supply the same borrowed windows and behavior probabilities as for
    /// [`crate::rl::returns::reanalyze_starts`]. Each window starts at
    /// depth one. A shorter window ends all remaining horizons there.
    ///
    /// Only depths with positive weight participate. Each distinct live
    /// successor is requested once with wrapping seed `seed + replay index`,
    /// even across overlapping windows. Keep the teacher fixed and its
    /// state value consistent with and without a recorded action.
    /// Compared with a single depth, mixing `A` active depths adds at
    /// most `O(A)` work per draw plus a linear pass over shorter prefixes,
    /// whose combined lengths are less than twice the selected window.
    ///
    /// # Errors
    ///
    /// As for [`crate::rl::returns::reanalyze_starts`]. Every active
    /// return must be finite before mixing. No partial batch is returned.
    pub fn reanalyze_starts<O, A, U: Utility, I, P: ActionEvaluator<O, A, U> + ?Sized>(
        &self,
        windows: &[&Sequence<'_, Transition<O, A, U, I>>],
        target: &mut P,
        gamma: f64,
        seed: u64,
        batch_limit: Option<NonZeroUsize>,
        behavior: impl FnMut(&I) -> Option<f64>,
    ) -> Result<Vec<U>, TraceError<P::Error>> {
        let active = self.weights().filter(|&(_, w)| w > 0.).collect::<Vec<_>>();
        let config = TraceConfig {
            gamma,
            lambda: 1.,
            seed,
            batch_limit,
        };
        refresh(windows, target, config, behavior, &active)
    }
}

fn refresh<O, A, U: Utility, I, P: ActionEvaluator<O, A, U> + ?Sized>(
    windows: &[&Sequence<'_, Transition<O, A, U, I>>],
    target: &mut P,
    config: TraceConfig,
    mut behavior: impl FnMut(&I) -> Option<f64>,
    active: &[(usize, f64)],
) -> Result<Vec<U>, TraceError<P::Error>> {
    discount(config.gamma)?;
    let decay = Lambda::new(config.lambda)?;
    let first = active.first().ok_or_else(missing)?.0;
    let last = active.last().ok_or_else(missing)?.0;
    if let Some(first) = windows.first()
        && windows.iter().any(|w| !w.same_buffer(first))
    {
        return Err(TraceError::MixedReplay);
    }
    let mut rows = Vec::with_capacity(windows.len());
    let draws = visit_windows(
        windows.iter().copied(),
        |window| {
            if last == 1 {
                return 1;
            }
            let mut steps = window.steps().take(last);
            let n = steps.len();
            steps
                .position(|row| row.next.backup(config.gamma).discount == 0.)
                .map_or(n, |i| i + 1)
        },
        |i, row, later| rows.push((i, row, later)),
    );

    // Check all selected transitions before the first teacher call.
    // Changing the batch limit must not hide a malformed later reward
    // behind a model error in the first group.
    for &(_, row, _) in &rows {
        super::super::check(row.next.raw_edge())?;
    }
    let limit = config.batch_limit.map_or(usize::MAX, NonZeroUsize::get);
    let mut queries = Vec::with_capacity(limit.min(rows.len()));
    let mut path = Vec::with_capacity(rows.len());
    // Never borrow the replay mutably or copy observations to build a batch.
    for group in rows.chunks(limit) {
        queries.clear();
        let begin = path.len();
        for &(i, row, later) in group {
            let edge = row.next.backup(config.gamma);
            if edge.discount != 0. {
                queries.push(ActionQuery {
                    observation: later.map_or(&row.next.observation, |next| &next.observation),
                    action: later.map(|next| &next.action),
                    seed: config.seed.wrapping_add(i as u64),
                });
            }
            path.push(Edge {
                backup: edge,
                next: None,
                behavior: later.and_then(|next| behavior(&next.info)),
            });
        }
        if queries.is_empty() {
            continue;
        }
        let values = evaluate(target, &queries)?;
        let live = path
            .get_mut(begin..)
            .ok_or_else(missing)?
            .iter_mut()
            .filter(|e| e.backup.discount != 0.);
        for (edge, estimate) in live.zip(values) {
            edge.next = Some(estimate);
        }
    }

    // The distinct shorter prefixes double in length. Together they
    // require fewer than twice as many edges as the available path.
    // Reuse its final return for every horizon reaching the same cut.
    let mut terms = Vec::new();
    draws
        .into_iter()
        .map(|(_, span)| {
            let edges = path.get(span).ok_or_else(missing)?;
            let full = backup(edges, decay)?;
            if first >= edges.len() {
                return Ok(full);
            }
            terms.clear();
            for &(depth, mass) in active {
                let value = if depth < edges.len() {
                    backup(edges.split_at(depth).0, decay)?
                } else {
                    full
                };
                terms.push((mass, value));
            }
            Ok(finite(policy_mean(terms.iter().copied()))?)
        })
        .collect()
}

fn backup<U: Utility, E>(edges: &[Edge<U>], decay: Lambda) -> Result<U, TraceError<E>> {
    let (last, earlier) = edges.split_last().ok_or_else(missing)?;
    match backwards(last, earlier, decay) {
        Err(TraceError::Return(Error::NonFinite)) if !earlier.is_empty() => {
            recover(earlier, last, decay)
        }
        result => result,
    }
}

fn backwards<U: Utility, E>(
    last: &Edge<U>,
    earlier: &[Edge<U>],
    decay: Lambda,
) -> Result<U, TraceError<E>> {
    let mut value = if let Some(estimate) = last.next {
        Continuation::bootstrap(last.backup, estimate.value)?
    } else {
        Continuation::new(last.backup.reward)
    };
    for edge in earlier.iter().rev() {
        let estimate = edge.next.ok_or_else(missing)?;
        value = value.branch(edge.backup, continuation(estimate, edge.behavior), decay)?;
        finite(value.value())?;
    }
    Ok(value.value())
}

// A suffix need not fit if its start wasn't sampled. Check all inputs
// in chronological order, including those beyond a closed trace.
#[cold]
fn recover<U: Utility, E>(
    earlier: &[Edge<U>],
    last: &Edge<U>,
    decay: Lambda,
) -> Result<U, TraceError<E>> {
    // Materialize the validated branches just once on this cold path,
    // even when recovery needs several coordinates and a second scan.
    let mut branches = Vec::with_capacity(earlier.len());
    for edge in earlier {
        let estimate = edge.next.ok_or_else(missing)?;
        let (reward, q, discount) = continuation(estimate, edge.behavior).terms(decay)?;
        branches.push([
            edge.backup,
            Backup { reward, discount },
            Backup {
                reward: q.scaled(-1.),
                discount: 1.,
            },
        ]);
    }
    let leaf = last.next.map_or(Ok(U::zero()), |e| finite(e.value))?;
    let edges = branches.iter().flatten().copied().chain([last.backup]);
    Ok(Continuation::recover_root(leaf, edges)?)
}
