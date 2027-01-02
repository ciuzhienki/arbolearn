//! One fixed layout for table states and the initial predictions of recurrent models.

use super::{Error, PackedTable, State, TableColumns, size, values::Snapshot};
use crate::Prediction;
use crate::kernel::prior::{normalized_prior, prior_scale};
use arbolearn::rl::planning::FiniteModel;

fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>, Error> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| Error::Dimensions)?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

// A single pass computes the common case. Revisit a row only to normalize it or to rescale weights near the limits of f64.
#[derive(Default)]
pub(super) struct Mass {
    peak: f64,
    total: f64,
    legal: u32,
}

impl Mass {
    #[inline]
    pub(super) fn add(&mut self, weight: f64) -> bool {
        if !weight.is_finite() || weight < 0. {
            return false;
        }
        self.peak = self.peak.max(weight);
        self.total += weight;
        self.legal += 1;
        true
    }

    #[inline]
    fn finish(self, row: &mut [f64], chance: bool) -> Option<()> {
        if chance && self.legal > 0 && self.peak == 0.0 {
            return None;
        }
        self.normalize(row);
        Some(())
    }

    #[inline]
    pub(super) fn normalize(self, row: &mut [f64]) {
        if self.legal == 0 || self.total == 1. {
            return;
        }
        let scale = prior_scale(self.peak, row.len());
        let mass = if scale == 1. {
            self.total
        } else {
            row.iter().filter(|p| **p >= 0.).map(|p| p / scale).sum()
        };
        for p in row {
            *p = normalized_prior(*p, scale, mass, self.legal);
        }
    }
}

// TransitionBatch::verify has checked the widths. Reuse these columns during
// discovery instead of building an entire temporary graph with no real edges.
pub(crate) fn normalize_replies(
    replies: &mut crate::recurrent::Replies,
    players: usize,
    actions: usize,
) -> Result<(), Error> {
    let rows = replies
        .records
        .iter()
        .zip(replies.value.chunks_exact(players))
        .zip(replies.prior.chunks_exact_mut(actions));
    for (state, ((meta, value), priors)) in rows.enumerate() {
        let invalid = Error::Model { state };
        if meta.player >= players || !value.iter().all(|v| v.is_finite()) {
            return Err(invalid);
        }
        let mut mass = Mass::default();
        for &weight in priors.iter() {
            if weight != -1. && !mass.add(weight) {
                return Err(invalid);
            }
        }
        mass.finish(priors, meta.chance).ok_or(invalid)?;
    }
    Ok(())
}

// Apply the mask before choosing the softmax origin. Preserve legal slots even when all logits are negative infinity.
pub(super) fn install_logits(row: &mut [f64], logits: &mut [f64]) -> Option<()> {
    for (&prior, logit) in row.iter().zip(&mut *logits) {
        if prior < 0. {
            *logit = f64::NEG_INFINITY;
        }
    }
    if !crate::nn::logit_weights(logits) {
        return None;
    }
    let mut mass = Mass::default();
    for (prior, &weight) in row.iter_mut().zip(logits.iter()) {
        if *prior >= 0. {
            *prior = weight;
            mass.add(weight);
        }
    }
    mass.normalize(row);
    Some(())
}

struct Row<'a, S, R> {
    player: usize,
    chance: bool,
    value: &'a [R],
    slots: S,
}

// A missing slot is illegal. On a recurrent model a legal slot has a prior but its link is still unknown.
type Slot<'a, R> = Option<(f64, Option<Link<'a, R>>)>;

#[derive(Clone, Copy)]
struct Link<'a, R> {
    child: usize,
    reward: &'a [R],
    discount: f64,
}

impl<P: Snapshot> PackedTable<P> {
    /// Normalize finite nonnegative priors over legal actions. Zero mass gives uniform decision priors. A chance node with actions needs at least one possible outcome.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent shapes, invalid players or links, non-finite values and invalid probabilities.
    /// Single precision normalizes in `f64` before rounding each row. It also rejects
    /// overflows and positive normalized priors that would round to zero.
    pub fn new(rows: &[State]) -> Result<Self, Error> {
        let rows = rows.iter().map(|r| Row {
            player: r.player,
            chance: r.chance,
            value: &r.value,
            slots: r.actions.iter().map(|slot| {
                let edge = slot.as_ref()?;
                Some((
                    edge.prior,
                    Some(Link {
                        child: edge.child,
                        reward: &edge.reward,
                        discount: edge.discount,
                    }),
                ))
            }),
        });
        Self::pack(rows)
    }

    /// Share the same predictions, transitions, and chance afterstates with `Planner::recurrent` in the host engine. Pack directly from the sparse model. The resulting dense table is independent of the input.
    ///
    /// # Errors
    ///
    /// Rejects a table too large to address or invalid edges as in [`Self::new`].
    pub fn from_finite(model: &FiniteModel) -> Result<Self, Error> {
        let width = model.width();
        Self::pack(model.nodes().iter().map(|node| {
            // FiniteModel stores legal edges in increasing action order, the same order used by its binary search. Leave gaps for masked moves and for padding up to the largest afterstate.
            let mut edges = node.edges.as_slice();
            let slots = (0..width).map(move |action| {
                let (edge, tail) = edges.split_first()?;
                if edge.action != action {
                    return None;
                }
                edges = tail;
                Some((
                    edge.prior,
                    Some(Link {
                        child: edge.next,
                        reward: std::slice::from_ref(&edge.reward),
                        discount: edge.discount,
                    }),
                ))
            });
            Row {
                player: 0,
                chance: node.chance,
                value: std::slice::from_ref(&node.value),
                slots,
            }
        }))
    }

    // Recurrent models expand edges lazily. Write the placeholder fields directly into the packed buffers.
    pub(crate) fn predictions<S>(inputs: &[Prediction<S>]) -> Result<Self, Error> {
        let rows = inputs.iter().map(|r| Row {
            player: r.player,
            chance: r.chance,
            value: &r.value,
            slots: r.priors.iter().map(|slot| slot.map(|prior| (prior, None))),
        });
        Self::pack(rows)
    }

    /// Pack the same model as [`Self::new`] from borrowed, row-major [`TableColumns`]. Infer the number of states from `player`, players from `value` and actions from `legal`. The result owns its data. No intermediate states, edges or reward vectors are allocated.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]. Checks all column lengths before reading any slots. An illegal slot ignores its prior, successor, reward, and discount.
    #[allow(clippy::indexing_slicing)]
    pub fn from_columns<F: Copy + Into<u8>>(
        columns: TableColumns<'_, F, impl Copy + Into<f64>>,
    ) -> Result<Self, Error> {
        let (states, players, actions) = columns.dimensions()?;
        Self::pack((0..states).map(|s| {
            let begin = s * players;
            let slots = (s * actions..(s + 1) * actions).map(|i| {
                if columns.legal[i].into() == 0 {
                    return None;
                }
                let start = i * players;
                Some((
                    columns.priors[i].into(),
                    Some(Link {
                        child: columns.child[i] as usize,
                        reward: &columns.reward[start..start + players],
                        discount: columns.discount[i].into(),
                    }),
                ))
            });
            Row {
                player: columns.player[s] as usize,
                chance: columns.chance.is_some_and(|flags| flags[s].into() != 0),
                value: &columns.value[begin..begin + players],
                slots,
            }
        }))
    }

    fn pack<'a, R: Copy + Into<f64> + 'a, S: ExactSizeIterator<Item = Slot<'a, R>>>(
        rows: impl ExactSizeIterator<Item = Row<'a, S, R>> + Clone,
    ) -> Result<Self, Error> {
        let first = rows.clone().next().ok_or(Error::Dimensions)?;
        let actions = first.slots.len();
        let players = first.value.len();
        let states = rows.len();
        if actions == 0 || players == 0 {
            return Err(Error::Dimensions);
        }
        let stride = size(actions, players + 1)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(size(states, players)?)
            .map_err(|_| Error::Dimensions)?;
        // Fix the output extents before the loop. Masked slots only need a negative prior. All other fields of those slots stay zero.
        let mut table = Self {
            order: Default::default(),
            states,
            actions,
            players,
            stochastic: false,
            compensated: false,
            state_bytes: 0,
            index: zeroed(size(states, actions + 2)?)?.into(),
            data: zeroed(size(states, stride)?)?.into(),
            weights: zeroed(size(states, actions)?)?.into(),
            values: values.into(),
        };
        table.fill(rows)?;
        Ok(table)
    }

    // Keep fallible allocations outside the slot loop. Inlining them here made the ARM build about 60% slower on wide stochastic models.
    #[inline(never)]
    fn fill<'a, R: Copy + Into<f64> + 'a, S: ExactSizeIterator<Item = Slot<'a, R>>>(
        &mut self,
        rows: impl ExactSizeIterator<Item = Row<'a, S, R>>,
    ) -> Result<(), Error> {
        use std::sync::Arc;
        let (actions, players, states) = (self.actions, self.players, self.states);
        let stride = actions * (players + 1);
        let index = Arc::make_mut(&mut self.index);
        let data = Arc::make_mut(&mut self.data);
        let weights = Arc::make_mut(&mut self.weights);
        let values = Arc::make_mut(&mut self.values);
        let buffers = index
            .chunks_exact_mut(actions + 2)
            .zip(data.chunks_exact_mut(stride))
            .zip(weights.chunks_exact_mut(actions));
        let mut scratch = zeroed(if P::SINGLE { actions } else { 0 })?;
        let mut stochastic = false;
        for (state, (row, ((header, packed), dst_priors))) in rows.zip(buffers).enumerate() {
            let invalid = Error::Model { state };
            if row.player >= players || row.value.len() != players || row.slots.len() != actions {
                return Err(invalid);
            }
            let [actor, chance, links @ ..] = header else {
                return Err(Error::Dimensions);
            };
            *actor = row.player as u32;
            *chance = u32::from(row.chance);
            for &v in row.value {
                values.push(P::value(v.into()).ok_or_else(|| invalid.clone())?);
            }
            stochastic |= row.chance;
            let priors = P::priors(dst_priors, &mut scratch);
            let mut mass = Mass::default();
            let slots = packed.chunks_exact_mut(players + 1);
            for (((slot, child), action), weight) in
                row.slots.zip(links).zip(slots).zip(&mut *priors)
            {
                let [discount, reward @ ..] = action else {
                    return Err(invalid);
                };
                let Some((prior, edge)) = slot else {
                    *weight = -1.;
                    continue;
                };
                if !mass.add(prior) {
                    return Err(invalid);
                }
                *weight = prior;
                if let Some(e) = edge {
                    if e.child >= states
                        || !(0.0..=1.).contains(&e.discount)
                        || e.reward.len() != players
                    {
                        return Err(invalid);
                    }
                    *child = e.child as u32;
                    *discount = P::value(e.discount).ok_or_else(|| invalid.clone())?;
                    if let ([src], [dst]) = (e.reward, &mut *reward) {
                        // Avoid a variable-length copy for the common scalar payoff.
                        *dst = P::value((*src).into()).ok_or_else(|| invalid.clone())?;
                    } else {
                        for (dst, &src) in reward.iter_mut().zip(e.reward) {
                            *dst = P::value(src.into()).ok_or_else(|| invalid.clone())?;
                        }
                    }
                } else {
                    *discount = P::value(1.).ok_or_else(|| invalid.clone())?;
                }
            }
            mass.finish(priors, row.chance)
                .ok_or_else(|| invalid.clone())?;
            P::commit(dst_priors, &scratch).ok_or(invalid)?;
        }
        self.stochastic = stochastic;
        Ok(())
    }
}
