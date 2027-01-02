//! Expose decisions to the policy and leave chance to the environment.

use super::Position;
use crate::game::{Game, Step as Move, Utility};
use crate::rl::{Discrete, Env, Step};
use crate::rng::Rng;
use crate::utility::{Backup, Prefix};

/// Invalid rules, chance draws, or interaction order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameError {
    ResetRequired,
    NoDecision,
    InvalidPlayer,
    InvalidAction,
    InvalidChance,
    ChanceLimit,
    InitialReward,
    InvalidDiscount,
    NonFinite,
}

impl std::fmt::Display for GameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ResetRequired => "reset the game before acting",
            Self::NoDecision => "expected a decision with at least one legal action",
            Self::InvalidPlayer => "player outside the reward vector",
            Self::InvalidAction => "action unavailable on this history",
            Self::InvalidChance => {
                "expected legal nonnegative chance weights with positive total mass"
            }
            Self::ChanceLimit => "too many consecutive chance outcomes",
            Self::InitialReward => "initial chance moves cannot pay rewards or change the discount",
            Self::InvalidDiscount => "game discount must be in [0, 1]",
            Self::NonFinite => "non-finite reward or return",
        })
    }
}

impl std::error::Error for GameError {}

/// Present a [`Game`] as a real environment. The initializer supplies a fresh position on each reset. Each step takes one decision and samples all following chance outcomes from the environment stream. Rewards and discounts compose along the realized path. A terminal utility is paid exactly once, discounted like the value of a child. A history-only terminal leaves the final state at the preceding position with an empty action list, as [`Game::try_play`] specifies.
///
/// Initial chance draws must be free of rewards and discounts, and lead to a decision. A reset has no reward slot. Use the initializer to sample other starting distributions explicitly.
#[derive(Clone, Debug)]
pub struct GameEnv<G: Game, F> {
    start: F,
    current: Option<Position<G>>,
    chance_limit: usize,
}

impl<G: Game, F: FnMut(&mut Rng) -> G> GameEnv<G, F> {
    /// Guard against malformed chance cycles after 1,024 consecutive outcomes.
    pub fn new(start: F) -> Self {
        Self {
            start,
            current: None,
            chance_limit: 1024,
        }
    }

    /// Set the maximum number of consecutive chance moves per real step or reset.
    #[must_use]
    pub fn with_chance_limit(mut self, limit: usize) -> Self {
        self.chance_limit = limit;
        self
    }
}

fn checked<U: Utility>(v: U) -> Result<U, GameError> {
    if crate::root::finite(v) {
        Ok(v)
    } else {
        Err(GameError::NonFinite)
    }
}

type Moved<U> = Result<(Backup<U>, Option<U>), GameError>;

/// Check one rules transition for both real interaction and recurrent search.
pub(super) fn play<G: Game>(state: &mut G, action: G::Action, initial: bool) -> Moved<G::Utility> {
    let (reward, discount) = if G::REWARDS {
        state.reward(action)
    } else {
        (G::Utility::zero(), 1.)
    };
    if !(0.0..=1.).contains(&discount) {
        return Err(GameError::InvalidDiscount);
    }
    if initial && (reward != G::Utility::zero() || discount != 1.) {
        return Err(GameError::InitialReward);
    }
    let step = Backup {
        reward: checked(reward)?,
        discount,
    };
    let outcome = match state.try_play(action) {
        Move::Legal => state.outcome(),
        Move::Illegal => return Err(GameError::InvalidAction),
        Move::Terminal(payoff) => Some(payoff),
    };
    Ok((step, outcome.map(checked).transpose()?))
}

type ResultStep<G> = Result<Step<Position<G>, <G as Game>::Utility>, GameError>;

fn advance<G: Game>(
    mut state: G,
    first: Option<G::Action>,
    limit: usize,
    rng: &mut Rng,
) -> ResultStep<G> {
    let mut path = Prefix::<G::Utility>::new();
    let mut chance = Vec::new();
    let mut draws = 0;
    let mut pending = first;
    loop {
        let action = if let Some(a) = pending.take() {
            a
        } else {
            if draws == 0 && state.outcome().is_some() {
                return Err(GameError::NoDecision);
            }
            chance.clear();
            if !state.chance_outcomes(&mut chance) {
                if state.to_move() >= G::Utility::PLAYERS {
                    return Err(GameError::InvalidPlayer);
                }
                let mut actions = Vec::new();
                state.legal_actions(&mut actions);
                actions.retain(|&a| !matches!(state.check_play(a), Move::Illegal));
                if actions.is_empty() {
                    return Err(GameError::NoDecision);
                }
                let mut step = Step::new(Discrete::new(state, actions), path.edge().reward);
                step.discount = path.edge().discount;
                return Ok(step);
            }
            if draws == limit {
                return Err(GameError::ChanceLimit);
            }
            draws += 1;
            chance.retain(|&(a, _)| !matches!(state.check_play(a), Move::Illegal));
            let i = rng
                .weighted_index(chance.iter().map(|&(_, w)| w))
                .ok_or(GameError::InvalidChance)?;
            chance.get(i).ok_or(GameError::InvalidChance)?.0
        };
        let (step, outcome) = play(&mut state, action, first.is_none())?;
        if G::REWARDS {
            path = path.append(step);
            checked(path.edge().reward)?;
        }
        if let Some(payoff) = outcome {
            let reward = checked(path.apply(payoff))?;
            return Ok(Step::terminal(Discrete::new(state, []), reward));
        }
    }
}

impl<G: Game, F: FnMut(&mut Rng) -> G> Env for GameEnv<G, F> {
    type Observation = Position<G>;
    type Action = G::Action;
    type Reward = G::Utility;
    type Error = GameError;

    fn reset(&mut self, rng: &mut Rng) -> Result<Position<G>, GameError> {
        self.current = None;
        let start = advance((self.start)(rng), None, self.chance_limit, rng)?;
        if start.end.done() {
            return Err(GameError::NoDecision);
        }
        self.current = Some(start.observation.clone());
        Ok(start.observation)
    }

    fn step(&mut self, action: &G::Action, rng: &mut Rng) -> ResultStep<G> {
        let obs = self.current.as_ref().ok_or(GameError::ResetRequired)?;
        if !obs.actions.contains(action) {
            return Err(GameError::InvalidAction);
        }
        let next = advance(obs.state.clone(), Some(*action), self.chance_limit, rng)?;
        self.current = (!next.end.done()).then(|| next.observation.clone());
        Ok(next)
    }
}
