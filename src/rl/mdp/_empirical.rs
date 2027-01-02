//! Estimate a finite Markov model from real one-step transitions.

use super::{BaselineModel, Branch, Error, Mdp, View};
use crate::rl::{End, Transition};
use crate::root::{SampleTotal, Samples};
use std::borrow::Cow;
use std::collections::{BTreeMap, btree_map::Entry};
use std::num::NonZeroU64;

/// A row cannot be assigned to a fixed finite model or the sample is incomplete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    Shape,
    State(usize),
    Action,
    Reward,
    Discount,
    Inconsistent(usize),
    Missing { state: usize, action: usize },
    Count,
    Model(Error),
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str("expected nonzero, addressable state and action counts"),
            Self::State(s) => write!(f, "invalid state or legal action list at state {s}"),
            Self::Action => f.write_str("the executed action must be legal"),
            Self::Reward => f.write_str("expected a finite reward"),
            Self::Discount => f.write_str("expected a discount between zero and one"),
            Self::Inconsistent(s) => write!(
                f,
                "inconsistent terminal status or legal actions at state {s}"
            ),
            Self::Missing { state, action } => {
                write!(f, "no sample for state {state}, action {action}")
            }
            Self::Count => f.write_str("sample count overflow"),
            Self::Model(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for FitError {}

// A stored successor has at least one observation. The unused zero count lets the common deterministic case fit in its original 24 bytes.
#[derive(Clone, Debug)]
enum Moment {
    Fixed {
        count: NonZeroU64,
        reward: f64,
        discount: f64,
    },
    Mixed(Box<Mixed>),
}

// Different option lengths can change the discount even if all the rewards agree.
#[derive(Clone, Debug)]
struct Mixed {
    count: u64,
    reward: SampleTotal,
    discount: SampleTotal,
}

impl Moment {
    fn add(&mut self, reward: f64, discount: f64) {
        // The enclosing action count was checked before changing any field.
        if let Self::Fixed {
            count,
            reward: r,
            discount: d,
        } = self
        {
            if reward == *r && discount == *d {
                *count = count.saturating_add(1);
                return;
            }
            *self = Self::Mixed(Box::new(Mixed {
                count: count.get(),
                reward: SampleTotal::Repeated(*r),
                discount: SampleTotal::Repeated(*d),
            }));
        }
        if let Self::Mixed(row) = self {
            row.reward.add(row.count, reward);
            row.discount.add(row.count, discount);
            row.count += 1;
        }
    }

    fn means(&self) -> (u64, f64, f64) {
        match self {
            Self::Fixed {
                count,
                reward,
                discount,
            } => (count.get(), *reward, *discount),
            Self::Mixed(row) => (
                row.count,
                row.reward.mean(row.count),
                row.discount.mean(row.count),
            ),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Distribution {
    total: u64,
    next: BTreeMap<usize, Moment>,
}

/// Learn successor probabilities, mean rewards, and mean discounts conditional on the successor. Round each successor probability and conditional mean only once when freezing a model. This preserves expected one-step returns for any fixed value function. It does not reproduce reward variance within a successor.
///
/// Use one ID per Markov state, including separate IDs for terminals. Reordering the same legal set is allowed. A time limit preserves the final state's actions and discount. Storage grows with observed states and transitions.
#[derive(Clone, Debug)]
pub struct Empirical {
    states: usize,
    actions: usize,
    legal: BTreeMap<usize, Vec<usize>>,
    rows: BTreeMap<(usize, usize), Distribution>,
    outcomes: usize,
}

impl Empirical {
    /// # Errors
    ///
    /// Rejects empty dimensions and tables too large to address.
    pub fn new(states: usize, actions: usize) -> Result<Self, FitError> {
        if states == 0
            || actions == 0
            || states > isize::MAX as usize / size_of::<super::Row>()
            || states
                .checked_mul(actions)
                .is_none_or(|n| n > isize::MAX as usize / size_of::<Vec<Branch>>())
        {
            return Err(FitError::Shape);
        }
        Ok(Self {
            states,
            actions,
            legal: BTreeMap::new(),
            rows: BTreeMap::new(),
            outcomes: 0,
        })
    }

    /// Number of distinct (state, action, successor) triples learned so far. A complete backup sweep visits each triple once regardless of its sample count.
    #[must_use]
    pub fn outcome_count(&self) -> usize {
        self.outcomes
    }

    /// Number of observations for a state and action, zero for unseen pairs.
    pub fn visits(&self, state: usize, action: usize) -> u64 {
        self.rows.get(&(state, action)).map_or(0, |d| d.total)
    }

    /// All known legal pairs still missing a sample, including successors of truncated rows.
    pub fn missing(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.legal
            .iter()
            .flat_map(|(&state, actions)| actions.iter().map(move |&action| (state, action)))
            .filter(|key| !self.rows.contains_key(key))
    }

    fn support<'a>(&self, obs: &'a View, terminal: bool) -> Result<Cow<'a, [usize]>, FitError> {
        let state = obs.state;
        if state >= self.states || (!terminal && obs.actions.is_empty()) {
            return Err(FitError::State(state));
        }
        // The common case is a repeated, already canonical mask. Borrow both lists on this path.
        let supplied = if terminal {
            &[][..]
        } else {
            obs.actions.as_slice()
        };
        let previous = self.legal.get(&state).map(Vec::as_slice);
        if previous == Some(supplied) {
            return Ok(Cow::Borrowed(supplied));
        }
        let mut actions = Cow::Borrowed(supplied);
        if !actions.is_sorted() {
            actions.to_mut().sort_unstable();
        }
        if actions.last().is_some_and(|&a| a >= self.actions)
            || actions.windows(2).any(|w| w.first() == w.last())
        {
            return Err(FitError::State(state));
        }
        if previous.is_some_and(|known| known != actions.as_ref()) {
            return Err(FitError::Inconsistent(state));
        }
        Ok(actions)
    }

    /// Add the action that was actually taken. The policy data is ignored. Supply one-step experience before multi-step return preprocessing.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, inconsistent legal sets, illegal actions, and values outside the finite range. On error the sample counts and known legal sets stay unchanged.
    pub fn observe<I>(&mut self, row: &Transition<View, usize, f64, I>) -> Result<(), FitError> {
        let state = row.observation.state;
        let next = row.next.observation.state;
        let legal = self.support(&row.observation, false)?;
        let after = self.support(&row.next.observation, row.next.end == End::Terminated)?;
        if state == next && legal != after {
            return Err(FitError::Inconsistent(state));
        }
        if legal.binary_search(&row.action).is_err() {
            return Err(FitError::Action);
        }
        let reward = row.next.reward;
        if !reward.is_finite() {
            return Err(FitError::Reward);
        }
        if !(0.0..=1.0).contains(&row.next.discount) {
            return Err(FitError::Discount);
        }
        let total = self
            .visits(state, row.action)
            .checked_add(1)
            .ok_or(FitError::Count)?;
        self.legal
            .entry(state)
            .or_insert_with(|| legal.into_owned());
        self.legal.entry(next).or_insert_with(|| after.into_owned());
        let dist = self.rows.entry((state, row.action)).or_default();
        dist.total = total;
        let discount = row.next.continuation();
        match dist.next.entry(next) {
            Entry::Occupied(mut entry) => entry.get_mut().add(reward, discount),
            Entry::Vacant(entry) => {
                // Normalize signed zeros just like the root's sum.
                entry.insert(Moment::Fixed {
                    count: NonZeroU64::MIN,
                    reward: 0. + reward,
                    discount: 0. + discount,
                });
                self.outcomes += 1;
            }
        }
        Ok(())
    }

    /// Freeze a model for simulation, value iteration, or search. Unseen IDs have no incoming or outgoing edges. Each known legal pair needs at least one sample, which does not guarantee statistical accuracy.
    ///
    /// # Errors
    ///
    /// Reports the first missing pair in increasing order, an invalid start, or a malformed distribution.
    pub fn snapshot(&self, start: usize) -> Result<Mdp, FitError> {
        if let Some((state, action)) = self.missing().next() {
            return Err(FitError::Missing { state, action });
        }
        self.observed_model(start)
    }

    /// Compile [baseline-constrained search](Mdp::baseline_model) directly from recorded transitions. Use data counts for the threshold. A legal action without a sample is safe to omit **only** when `minimum > 0` and its fixed probability is exactly zero. Neither planning nor [deployment](BaselineModel::expand) can then use it.
    ///
    /// Supply one full-width baseline row per state, including zeros for terminals and unseen IDs. The restriction applies to every live state in the data, including observations at truncation. Calling this method leaves the data and [missing pairs](Self::missing) intact.
    ///
    /// # Errors
    ///
    /// As for [a full snapshot](Self::snapshot) and [the constraint](Mdp::baseline_model).
    /// A required but unseen action returns [`FitError::Missing`]. An all-zero row cannot turn a known live state into a terminal.
    pub fn baseline_model(
        &self,
        start: usize,
        baseline: &[impl AsRef<[f64]>],
        minimum: u64,
    ) -> Result<BaselineModel, FitError> {
        if baseline.len() != self.states {
            return Err(FitError::Model(Error::Shape));
        }
        for (&state, legal) in &self.legal {
            if legal.is_empty() {
                continue;
            }
            let row = baseline.get(state).ok_or(FitError::Shape)?.as_ref();
            if row.len() != self.actions {
                return Err(FitError::Model(Error::Shape));
            }
            // Check before removing unsupported actions. Otherwise a truncated successor with no outgoing samples would silently become a terminal in the observed model.
            crate::root::decision_mass(row.iter().copied())
                .map_err(|_| FitError::Model(Error::Policy { state }))?;
            for &action in legal {
                if (minimum == 0 || row.get(action) != Some(&0.)) && self.visits(state, action) == 0
                {
                    return Err(FitError::Missing { state, action });
                }
            }
        }
        self.observed_model(start)?
            .constrain(
                baseline,
                minimum,
                |s, a| self.visits(s, a),
                |s| self.legal.get(&s).map(Vec::as_slice),
            )
            .map_err(FitError::Model)
    }

    fn observed_model(&self, start: usize) -> Result<Mdp, FitError> {
        if self.legal.get(&start).is_none_or(Vec::is_empty) {
            return Err(FitError::Model(Error::Start));
        }
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.states)
            .map_err(|_| FitError::Shape)?;
        for _ in 0..self.states {
            let mut actions = Vec::new();
            actions
                .try_reserve_exact(self.actions)
                .map_err(|_| FitError::Shape)?;
            actions.resize_with(self.actions, Vec::new);
            states.push(actions);
        }
        for (&(state, action), dist) in &self.rows {
            let branches = states
                .get_mut(state)
                .and_then(|s| s.get_mut(action))
                .ok_or(FitError::Shape)?;
            branches.extend(dist.next.iter().map(|(&next, stat)| {
                let (count, reward, discount) = stat.means();
                Branch {
                    next,
                    probability: Samples::count_ratio(u128::from(count), u128::from(dist.total)),
                    reward,
                    discount,
                }
            }));
        }
        super::Table::from_normalized(start, states)
            .map(Mdp::from)
            .map_err(FitError::Model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frozen_model_rounds_each_successor_frequency_only_once() {
        let mut data = Empirical::new(4, 1).unwrap();
        for next in [1, 2, 2, 2, 2, 3] {
            data.observe(&Transition {
                observation: View::new(0, [0]),
                action: 0,
                next: crate::rl::Step::terminal(View::new(next, []), 1.),
                info: (),
            })
            .unwrap();
        }
        let probabilities = |model: Mdp| {
            model
                .outcomes(0, 0)
                .unwrap()
                .iter()
                .map(|b| b.probability)
                .collect::<Vec<_>>()
        };
        // In successor order these three rounded shares sum to 1.next_down().
        assert_eq!(
            probabilities(data.snapshot(0).unwrap()),
            [1. / 6., 4. / 6., 1. / 6.]
        );
        // Simulate a long stream without processing quadrillions of rows.
        let n = 1_u64 << 53;
        let frequencies = [n, n + 1, n + 3];
        let dist = data.rows.get_mut(&(0, 0)).unwrap();
        dist.total = frequencies.iter().sum();
        for (moment, visits) in dist.next.values_mut().zip(frequencies) {
            let Moment::Fixed { count, .. } = moment else {
                panic!()
            };
            *count = NonZeroU64::new(visits).unwrap();
        }
        let third = 1_f64 / 3.;
        assert_eq!(
            probabilities(data.snapshot(0).unwrap()),
            [third.next_down(), third, third.next_up()]
        );
    }

    #[test]
    fn a_full_action_rejects_new_successors_before_recording_their_masks() {
        let mut data = Empirical::new(2, 1).unwrap();
        let mut row = Transition {
            observation: View::new(0, [0]),
            action: 0,
            next: crate::rl::Step::new(View::new(0, [0]), 1.),
            info: (),
        };
        data.observe(&row).unwrap();
        let dist = data.rows.get_mut(&(0, 0)).unwrap();
        dist.total = u64::MAX;
        let Moment::Fixed { count, .. } = dist.next.get_mut(&0).unwrap() else {
            panic!()
        };
        *count = NonZeroU64::MAX;
        let before = data.snapshot(0).unwrap();
        row.next.observation.state = 1;
        assert_eq!(data.observe(&row), Err(FitError::Count));
        assert_eq!(data.visits(0, 0), u64::MAX);
        assert_eq!(data.outcome_count(), 1);
        assert_eq!(data.missing().next(), None);
        let after = data.snapshot(0).unwrap();
        assert_eq!(after.outcomes(0, 0), before.outcomes(0, 0));
    }

    #[test]
    fn a_constant_successor_keeps_its_original_size_and_no_heap_totals() {
        assert_eq!(size_of::<Moment>(), size_of::<(u64, f64, f64)>());
        let mut row = Moment::Fixed {
            count: NonZeroU64::MIN,
            reward: 1.,
            discount: 0.97,
        };
        for _ in 1..1024 {
            row.add(1., 0.97);
        }
        assert!(matches!(row, Moment::Fixed { .. }));
        row.add(0., 0.97);
        assert_eq!(row.means(), (1025, 1024. / 1025., 0.97));
        let Moment::Mixed(fields) = row else { panic!() };
        assert!(matches!(fields.reward, SampleTotal::Sum(_)));
        assert!(matches!(fields.discount, SampleTotal::Repeated(_)));
    }
}
