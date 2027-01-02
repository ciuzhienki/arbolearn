//! Map a rules encoder and sparse search probabilities to a dense training batch.

use super::{Device, Encoded, Error, Learner, Network, PolicyValue};
use crate::_network::{append, check_rate};
use arbolearn::game::{Game, Utility};
use arbolearn::rl::control::Error as DataError;
use arbolearn::rl::planning::{Position, RecordedSearchRow, SearchDecision, SearchRow};
use arbolearn::root::TrainingTargets;

/// The fixed-coordinate utility of a game position, independent of the policy label.
pub type ValueSample<'a, G> = (&'a G, <G as Game>::Utility);

/// A position and borrowed targets from a search or a separate teacher. No played action or transition is required.
pub type PolicySample<'a, G> = (
    &'a Position<G>,
    &'a TrainingTargets<<G as Game>::Action, <G as Game>::Utility>,
);

struct Label<'a, G: Game> {
    observation: &'a Position<G>,
    action: Option<G::Action>,
    info: &'a TrainingTargets<G::Action, G::Utility>,
}

/// Describe the game's input features and the output slot of each possible decision. Slots only need to be distinct within a state. Chance probabilities come from the rules.
pub trait Encoding {
    type State: Game;
    fn features(&self, state: &Self::State) -> Vec<f32>;
    fn slot(&self, state: &Self::State, action: <Self::State as Game>::Action) -> usize;
}

impl<M: Network, C: Encoding> PolicyValue<M, C> {
    /// A model with `N + P` columns can represent `N` actions for a game with `P` players.
    ///
    /// # Errors
    ///
    /// Rejects invalid widths, missing action or value columns, and invalid learning rates.
    pub fn new(
        network: M,
        encoding: C,
        device: &Device,
        learning_rate: f64,
    ) -> Result<Self, Error> {
        let players = usize::from(<C::State as Game>::Utility::PLAYERS);
        Self::build(network, encoding, players, device, learning_rate)
    }

    /// Use a scalar value for the player to move in a two-player zero-sum game. Pair this with features relative to that player. Search and replay still use the fixed coordinates of [`arbolearn::game::ZeroSum`]. On chance states the scalar represents player zero. Terminal payoffs come from the rules.
    ///
    /// # Errors
    ///
    /// Requires at least one policy logit followed by a value, positive input width, and a finite positive learning rate.
    pub fn for_mover(
        network: M,
        encoding: C,
        device: &Device,
        learning_rate: f64,
    ) -> Result<Self, Error>
    where
        C::State: Game<Utility = arbolearn::game::ZeroSum>,
    {
        let mut learner = Self::build(network, encoding, 1, device, learning_rate)?;
        learner.mover = true;
        Ok(learner)
    }

    /// Fit the distribution and value in each row's `info`. To learn from realized returns, replace `info.value` with the corresponding return before adding the row to replay. Policy loss is cross entropy over available actions. Value loss is mean squared error over players. Returns the mean combined loss before this update.
    ///
    /// # Errors
    ///
    /// Rejects terminal or chance states, unavailable actions, invalid input features, malformed targets, and invalid model output before stepping Adam. The observation can restrict legal actions. Omitted probabilities are zero.
    pub fn update(&mut self, rows: &[&SearchRow<C::State>]) -> Result<f32, Error> {
        self.update_with_rate(rows, self.rate)
    }

    /// Use a different learning rate for just this batch. Keeps the existing Adam state and default rate.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::update`]. Requires a finite rate above zero before processing the batch.
    pub fn update_with_rate(
        &mut self,
        rows: &[&SearchRow<C::State>],
        rate: f64,
    ) -> Result<f32, Error> {
        self.fit(rows.len(), rate, None, |i| {
            let row = rows.get(i)?;
            Some(Label {
                observation: &row.observation,
                action: Some(row.action),
                info: &row.info,
            })
        })
    }

    /// Fit the original search labels retained by [`arbolearn::rl::control::Collector`]. An exploratory action still has to be legal. The behavior probability is for off-policy corrections and does not weight this supervised loss.
    ///
    /// # Errors
    ///
    /// As [`Self::update`]. Callers can pass the same rows to [`arbolearn::rl::returns::reanalyze_vtrace`] to validate and use the probabilities.
    pub fn update_recorded(&mut self, rows: &[&RecordedSearchRow<C::State>]) -> Result<f32, Error> {
        self.fit(rows.len(), self.rate, None, |i| {
            let row = rows.get(i)?;
            Some(Label {
                observation: &row.observation,
                action: Some(row.action),
                info: &row.info.targets,
            })
        })
    }

    /// Encode, validate and upload a fixed set of labels for [`Self::update_prepared`]. The resulting batch can outlive the positions, labels, and encoder.
    ///
    /// # Errors
    ///
    /// Uses the same checks and value coordinates as [`Self::update_targets`].
    pub fn prepare_targets(
        &self,
        rows: &[PolicySample<'_, C::State>],
        values: Option<&[ValueSample<'_, C::State>]>,
    ) -> Result<super::PreparedBatch, Error> {
        if values.is_some_and(|v| v.len() != rows.len()) {
            return Err(Error::Dimensions);
        }
        self.prepare(rows.len(), |range, device| {
            let policies = rows.get(range.clone()).ok_or(Error::Dimensions)?;
            let separate = values
                .map(|v| v.get(range).ok_or(Error::Dimensions))
                .transpose()?;
            Ok(self.encode_targets(policies, separate)?.tensors(device))
        })
    }

    pub(super) fn encode_targets(
        &self,
        rows: &[PolicySample<'_, C::State>],
        values: Option<&[ValueSample<'_, C::State>]>,
    ) -> Result<Encoded, Error> {
        Encoded::new(
            values,
            rows.iter().map(|&(observation, info)| {
                Some(Label {
                    observation,
                    action: None,
                    info,
                })
            }),
            &self.encoding,
            self.network.inputs(),
            self.actions,
            self.mover,
        )
    }

    /// Fit borrowed labels directly. Use `None` to train both heads at each root. Supply one separate value example per policy to replace the entire critic batch as in [`Self::update_decisions_with_values`]. A single tree can teach several students through different root rules.
    ///
    /// # Errors
    ///
    /// As [`Self::update`], except that there is no played action to check. Separate value examples must match the policy batch length.
    pub fn update_targets(
        &mut self,
        rows: &[PolicySample<'_, C::State>],
        values: Option<&[ValueSample<'_, C::State>]>,
    ) -> Result<f32, Error> {
        if values.is_some_and(|v| v.len() != rows.len()) {
            return Err(Error::Dimensions);
        }
        self.fit(rows.len(), self.rate, values, |i| {
            let &(observation, info) = rows.get(i)?;
            Some(Label {
                observation,
                action: None,
                info,
            })
        })
    }

    /// Train on decisions from [`arbolearn::rl::reanalyze`] without constructing fictitious transitions. Pair each position with the decision at the same index.
    ///
    /// # Errors
    ///
    /// Requires matching lengths and the same legal actions, finite features, and valid targets as [`Self::update`].
    pub fn update_decisions(
        &mut self,
        positions: &[&Position<C::State>],
        decisions: &[SearchDecision<C::State>],
    ) -> Result<f32, Error> {
        self.fit_decisions(positions, decisions, None)
    }

    /// Fit the search policies at `positions` and the values at a second, equally sized set of positions. This replaces the value in each decision. Use fixed player coordinates for `values`, including with [`Self::for_mover`]. A sample can come from a different episode. Sampling both sides of a game can expose losing positions that never appear at selected roots.
    ///
    /// # Errors
    ///
    /// Checks lengths, legal policy targets and features as in [`Self::update_decisions`]. Value positions must be live decisions with a valid actor and finite targets.
    pub fn update_decisions_with_values(
        &mut self,
        positions: &[&Position<C::State>],
        decisions: &[SearchDecision<C::State>],
        values: &[ValueSample<'_, C::State>],
    ) -> Result<f32, Error> {
        self.fit_decisions(positions, decisions, Some(values))
    }

    fn fit_decisions(
        &mut self,
        positions: &[&Position<C::State>],
        decisions: &[SearchDecision<C::State>],
        values: Option<&[ValueSample<'_, C::State>]>,
    ) -> Result<f32, Error> {
        if positions.len() != decisions.len() || values.is_some_and(|v| v.len() != positions.len())
        {
            return Err(Error::Dimensions);
        }
        self.fit(positions.len(), self.rate, values, |i| {
            let decision = decisions.get(i)?;
            Some(Label {
                observation: positions.get(i)?,
                action: Some(decision.action),
                info: &decision.info,
            })
        })
    }

    fn fit<'a>(
        &mut self,
        count: usize,
        rate: f64,
        values: Option<&[ValueSample<'_, C::State>]>,
        at: impl Fn(usize) -> Option<Label<'a, C::State>>,
    ) -> Result<f32, Error>
    where
        C::State: 'a,
    {
        check_rate(rate)?;
        let inputs = self.network.inputs();
        self.devices.optimize(
            &mut self.network,
            &mut self.optimizer,
            rate,
            count,
            |range, device| {
                let batch = Encoded::new(
                    values
                        .map(|v| v.get(range.clone()).ok_or(Error::Dimensions))
                        .transpose()?,
                    range.map(&at),
                    &self.encoding,
                    inputs,
                    self.actions,
                    self.mover,
                )?
                .tensors(device);
                Ok(move |model: &M| batch.loss(model))
            },
        )
    }
}

impl<M: Network, C: Encoding> Learner<SearchRow<C::State>> for PolicyValue<M, C> {
    type Report = f32;
    type Error = Error;
    fn update(&mut self, batch: &[&SearchRow<C::State>]) -> Result<f32, Error> {
        PolicyValue::update(self, batch)
    }
}

impl<M: Network, C: Encoding> Learner<RecordedSearchRow<C::State>> for PolicyValue<M, C> {
    type Report = f32;
    type Error = Error;
    fn update(&mut self, batch: &[&RecordedSearchRow<C::State>]) -> Result<f32, Error> {
        self.update_recorded(batch)
    }
}

// Reuse the rule and slot buffers across the batch. The observation may intentionally expose a strict subset of the rules.
struct Mask<A> {
    legal: Vec<A>,
    chance: Vec<(A, f64)>,
    slots: Vec<Option<A>>,
}

fn fill<C: Encoding>(
    row: &Label<'_, C::State>,
    encoding: &C,
    scratch: &mut Mask<<C::State as Game>::Action>,
    illegal: &mut [bool],
    probabilities: &mut [f32],
) -> Result<(), Error> {
    let obs = row.observation;
    if obs.actions.is_empty() {
        return Err(DataError::NoActions.into());
    }
    let Mask {
        legal,
        chance,
        slots,
    } = scratch;
    chance.clear();
    if obs.state.outcome().is_some()
        || obs.state.chance_outcomes(chance)
        || obs.state.to_move() >= <C::State as Game>::Utility::PLAYERS
        || row.action.is_some_and(|a| !obs.actions.contains(&a))
    {
        return Err(DataError::IllegalAction.into());
    }
    legal.clear();
    obs.state.legal_actions(legal);
    slots.fill(None);
    for (index, &action) in obs.actions.iter().enumerate() {
        if (legal.get(index) != Some(&action) && !legal.contains(&action))
            || matches!(obs.state.check_play(action), arbolearn::game::Step::Illegal)
        {
            return Err(DataError::IllegalAction.into());
        }
        let i = encoding.slot(&obs.state, action);
        if slots
            .get_mut(i)
            .ok_or(Error::ActionSlot)?
            .replace(action)
            .is_some()
        {
            return Err(Error::DuplicateSlot);
        }
        *illegal.get_mut(i).ok_or(Error::ActionSlot)? = false;
    }
    row.info
        .policy_mass_with_tolerance(super::POLICY_TOLERANCE)
        .map_err(|_| Error::PolicyTarget)?;
    for (index, &(action, p)) in row.info.policy.iter().enumerate() {
        // Encoders only have to accept actions that actually belong to this decision.
        if obs.actions.get(index) != Some(&action) && !obs.actions.contains(&action) {
            return Err(Error::PolicyTarget);
        }
        let i = encoding.slot(&obs.state, action);
        if slots.get_mut(i).and_then(Option::take) != Some(action) {
            return Err(Error::PolicyTarget);
        }
        *probabilities.get_mut(i).ok_or(Error::PolicyTarget)? = p as f32;
    }
    Ok(())
}

impl Encoded {
    fn new<'a, C: Encoding<State: 'a>>(
        separate: Option<&[ValueSample<'_, C::State>]>,
        rows: impl ExactSizeIterator<Item = Option<Label<'a, C::State>>>,
        encoding: &C,
        inputs: usize,
        actions: usize,
        mover: bool,
    ) -> Result<Self, Error> {
        let players = <C::State as Game>::Utility::PLAYERS;
        let width = if mover { 1 } else { usize::from(players) };
        let mut batch =
            Self::allocate(rows.len(), separate.map(<[_]>::len), inputs, actions, width)?;
        batch.probabilities.resize(batch.illegal.len(), 0.);
        let mut add_value =
            |state: &C::State, value| append_value(&mut batch.values, state, value, mover);
        let mut scratch = Mask {
            legal: Vec::new(),
            chance: Vec::new(),
            slots: vec![None; actions],
        };
        for ((row, mask), target) in rows
            .zip(batch.illegal.chunks_exact_mut(actions))
            .zip(batch.probabilities.chunks_exact_mut(actions))
        {
            let row = row.ok_or(Error::Dimensions)?;
            fill(&row, encoding, &mut scratch, mask, target)?;
            append(
                &encoding.features(&row.observation.state),
                inputs,
                &mut batch.features,
            )?;
            if separate.is_none() {
                add_value(
                    &row.observation.state,
                    row.info.value.ok_or(Error::ValueTarget)?,
                )?;
            }
        }
        if let Some(samples) = separate {
            for &(state, value) in samples {
                scratch.chance.clear();
                if state.outcome().is_some()
                    || state.chance_outcomes(&mut scratch.chance)
                    || state.to_move() >= players
                {
                    return Err(Error::ValueTarget);
                }
                append(&encoding.features(state), inputs, &mut batch.features)?;
                add_value(state, value)?;
            }
        }
        Ok(batch)
    }
}

pub(super) fn append_value<G: Game>(
    values: &mut Vec<f32>,
    state: &G,
    value: G::Utility,
    mover: bool,
) -> Result<(), Error> {
    let range = if mover {
        let p = state.to_move();
        p..p + 1
    } else {
        0..G::Utility::PLAYERS
    };
    for p in range {
        let v = value.of(p) as f32;
        if !v.is_finite() {
            return Err(Error::ValueTarget);
        }
        values.push(v);
    }
    Ok(())
}
