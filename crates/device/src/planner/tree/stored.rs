//! Apply a root target without passing over the interior. The dense
//! report already contains the completion for each available action.
use super::*;
use crate::{Columns, planner::decisions::Report};
use arbolearn::root::PolicyCost;

pub(super) struct Rows {
    columns: Columns,
    costs: Vec<PolicyCost>,
}

impl Rows {
    // Check all column extents against the same row count before slicing.
    #[allow(clippy::indexing_slicing)]
    pub(super) fn new<U: Utility>(trees: Trees, read: Read, target: Target) -> Result<Self, Error> {
        let mut columns = match trees {
            Trees::Host(forest, _) => forest.into_columns(),
            #[cfg(feature = "cuda")]
            Trees::Cuda(forest) => forest.columns()?,
        };
        let Read {
            actors,
            priors,
            single,
        } = read;
        let actors = actors.ok_or(Error::Dimensions)?;
        let n = actors.len();
        let a = columns.actions;
        let p = columns.players;
        let size = crate::table::size(n, a)?;
        if a == 0
            || p == 0
            || p != usize::from(U::PLAYERS)
            || columns.action.len() != n
            || columns.improved.len() != size
            || columns.visits.len() != size
            || columns.qvalues.len() != crate::table::size(size, p)?
            || columns.policy_value.len() != crate::table::size(n, p)?
            || priors.as_ref().is_some_and(|w| w.len() != size)
        {
            return Err(Error::Dimensions);
        }
        let mut costs = Vec::new();
        let mut mask = Vec::new();
        let mut scores = Vec::new();
        let priced = matches!(target, Target::Prior(u) if u.charges());
        for (row, actor) in actors.into_iter().enumerate() {
            let played = usize::try_from(columns.action[row])
                .ok()
                .filter(|&i| i < a)
                .ok_or(Error::Root { row })?;
            let range = row * a..(row + 1) * a;
            let weights = priors.as_ref().map_or(&[][..], |v| &v[range.clone()]);
            let visits = &columns.visits[range.clone()];
            let q = &columns.qvalues[range.start * p..range.end * p];
            let policy = &mut columns.improved[range];
            let value = &mut columns.policy_value[row * p..(row + 1) * p];
            if !single && target == Target::Improved {
                hide_excluded(policy, weights);
                continue;
            }
            scores.clear();
            scores.extend(q.chunks_exact(p));
            let cost = Report {
                actor,
                recommendation: Some(played),
                visits,
                scores: &scores,
                priors: weights,
                policy,
                value,
            }
            .apply(target, &mut mask)
            .map_err(|e| row_error(row, e))?;
            if priced {
                costs.push(cost);
            }
            // Preserve a zero-weight alternative in the support. The
            // collection and query paths both recognize -1 as absent.
            match target {
                Target::Weighted(_) | Target::Prior(_) => {
                    for (w, &count) in policy.iter_mut().zip(visits) {
                        if count == 0 {
                            *w = -1.;
                        }
                    }
                }
                Target::Improved | Target::Recommended => hide_excluded(policy, weights),
            }
        }
        Ok(Self { columns, costs })
    }

    pub(super) fn collect<U: Utility>(
        self,
        options: Decisions,
        streams: Vec<&mut Rng>,
    ) -> Result<PolicyBatch<Row<U>>, Error> {
        let c = self.columns;
        PlayRows {
            actions: c.actions,
            players: c.players,
            recommendations: c.action,
            weights: c.improved,
            payoffs: c.policy_value,
            costs: self.costs,
        }
        .choose(options, streams)
    }

    pub(super) fn estimates<U: Utility>(
        &self,
        slots: &[Option<usize>],
    ) -> Result<PolicyBatch<ActionEstimate<U>>, Error> {
        let c = &self.columns;
        if slots.len() != c.action.len() {
            return Err(Error::Dimensions);
        }
        slots
            .iter()
            .zip(c.policy_value.chunks_exact(c.players))
            .enumerate()
            .map(|(row, (slot, v))| {
                let invalid = || Error::Root { row };
                let value = read_payoff(v).map_err(|_| invalid())?;
                let cost = self.costs.get(row).copied().unwrap_or_default();
                let Some(&action) = slot.as_ref() else {
                    return Ok((ActionEstimate::bootstrap(value), cost));
                };
                let start = row * c.actions;
                let weights = c
                    .improved
                    .get(start..start + c.actions)
                    .ok_or(Error::Dimensions)?;
                if weights.get(action).is_none_or(|&p| p == -1.) {
                    return Err(invalid());
                }
                // PlayRows omits absent slots. Keep the dense index while
                // leaving their contribution to the sampled mass at zero.
                let visible = weights.iter().map(|&p| if p == -1. { 0. } else { p });
                let probability = arbolearn::root::Selection::Sample
                    .probability(visible, action)
                    .ok_or_else(invalid)?;
                let i = start + action;
                let q = c
                    .qvalues
                    .get(i * c.players..(i + 1) * c.players)
                    .ok_or(Error::Dimensions)?;
                let q = read_payoff(q).map_err(|_| invalid())?;
                Ok((
                    ActionEstimate {
                        value,
                        q,
                        probability,
                    },
                    cost,
                ))
            })
            .collect()
    }
}

// The stored improved distribution covers all dense positions. A
// planner returns only actions available in the current observation.
fn hide_excluded(policy: &mut [f64], weights: &[f64]) {
    for (w, &p) in policy.iter_mut().zip(weights) {
        if p < 0. {
            *w = -1.;
        }
    }
}
