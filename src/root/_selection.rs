//! Executing a root policy is independent of the rule that produced it.

use super::{Rng, TrainingTargets};
use crate::rng::{WeightScale, weight_peak};
use std::borrow::Borrow;

// Once the peak is known, account for every slot exactly once in proposal
// order. Keep the original weights for conditional payoff calculations.
#[derive(Default)]
pub(super) struct SampleMass {
    total: f64,
    selected: f64,
}

impl SampleMass {
    #[inline]
    fn scale(&mut self, p: f64, peak: f64) -> f64 {
        let scaled = p / peak;
        self.total += scaled;
        scaled
    }

    #[inline]
    pub(super) fn add(&mut self, p: f64, peak: f64, selected: bool) {
        let scaled = self.scale(p, peak);
        if selected {
            self.selected += scaled;
        }
    }

    pub(super) fn probability(&self) -> f64 {
        if self.selected == 0. {
            0.
        } else {
            self.selected / self.total
        }
    }
}

/// Select from existing weights, including learned priors and improved policies.
/// Use [`super::Rule`] first if you have action values or logits.
///
/// ```
/// use arbolearn::rng::Rng;
/// use arbolearn::root::Selection;
/// let weights = [1., 2., 2.];
/// let mut rng = Rng::new(7);
/// assert_eq!(Selection::Mode.draw(weights.into_iter(), &mut rng), Some((1, 1.)));
/// assert_eq!(Selection::Sample.probability(weights.into_iter(), 1), Some(0.4));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Draw in proportion to the supplied weights.
    Sample,
    /// Choose the first maximum deterministically. Ties in [`super::Rule::GREEDY`] instead receive equal target probabilities.
    Mode,
}

impl Selection {
    /// Return the selected slot and its execution probability. [`Self::Sample`] usually consumes one word, refining a quantile at a probability boundary if needed. [`Self::Mode`] leaves the stream unchanged. Negative or non-finite weights, empty inputs and zero total mass return `None` without a draw.
    pub fn draw(
        self,
        weights: impl Iterator<Item = f64> + Clone,
        rng: &mut Rng,
    ) -> Option<(usize, f64)> {
        match self {
            Self::Sample => rng.weighted_choice(weights),
            Self::Mode => Self::mode(weights).map(|i| (i, 1.)),
        }
    }

    /// Probability that [`Self::draw`] selects this slot, with the same validation and normalization. Returns `None` for an unknown slot.
    pub fn probability(
        self,
        weights: impl Iterator<Item = f64> + Clone,
        slot: usize,
    ) -> Option<f64> {
        let weight = weights.clone().nth(slot)?;
        match self {
            Self::Sample => Some(WeightScale::new(weights)?.probability(weight)),
            Self::Mode => Some(f64::from(Self::mode(weights)? == slot)),
        }
    }

    /// Index of the first largest weight. Uses the same checks as [`Self::draw`].
    pub fn mode(weights: impl Iterator<Item = f64>) -> Option<usize> {
        weight_peak(weights).map(|(i, _)| i)
    }
}

/// Choose one action for each of `N` scoring rules on the same root.
/// Scan the proposals once without allocating policies. Supply only
/// eligible slots. Scores may be negative and need no normalization.
///
/// Each column gives the same action as applying [`super::Rule::GREEDY`]
/// to its scores followed by [`TrainingTargets::preferred_mode`].
/// Keep the preferred action on exact ties for the maximum. Otherwise
/// take the first maximum in input order. Duplicate proposals stay separate.
///
/// ```
/// use arbolearn::root::preferred_maxima;
/// let proposals = [('a', [-2., 1., 0.]), ('b', [-3., 1., 4.])];
/// assert_eq!(preferred_maxima('b', proposals)?, ['a', 'b', 'b']);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Rejects an empty root, zero scoring rules or a nonfinite score,
/// including a nonfinite score on a losing proposal.
pub fn preferred_maxima<A: Copy + PartialEq, const N: usize>(
    preferred: A,
    proposals: impl IntoIterator<Item = (A, [f64; N])>,
) -> Result<[A; N], super::Error> {
    if N == 0 {
        return Err(super::Error::Dimensions);
    }
    let mut proposals = proposals.into_iter();
    let (first, mut best) = proposals.next().ok_or(super::Error::NoDecision)?;
    if !best.iter().all(|score| score.is_finite()) {
        return Err(super::Error::NonFinite);
    }
    let mut chosen = [first; N];
    for (action, scores) in proposals {
        for ((winner, peak), score) in chosen.iter_mut().zip(&mut best).zip(scores) {
            if !score.is_finite() {
                return Err(super::Error::NonFinite);
            }
            if score > *peak || (score == *peak && action == preferred && *winner != preferred) {
                *peak = score;
                *winner = action;
            }
        }
    }
    Ok(chosen)
}

impl<A, U> TrainingTargets<A, U> {
    /// Choose a modal proposal, keeping `preferred` if it shares the
    /// largest weight. Other ties use proposal order, as in [`Selection::Mode`].
    /// Invalid weights or a row without positive mass yield `None`.
    ///
    /// Use [`super::Rule::GREEDY`] to preserve exact ties in fitted scores.
    /// [`super::Rule::Argmax`] already breaks them when making its target.
    ///
    /// ```
    /// use arbolearn::root::{Branch, Rule};
    /// let actions = [Branch::new('a', -1.), Branch::new('b', -1.)];
    /// let labels = Rule::GREEDY.targets(0, actions)?;
    /// assert_eq!(labels.preferred_mode(&'b'), Some(&'b'));
    /// assert_eq!(labels.preferred_mode(&'c'), Some(&'a'));
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    #[must_use]
    pub fn preferred_mode(&self, preferred: &A) -> Option<&A>
    where
        A: PartialEq,
    {
        let (first, high) = weight_peak(self.policy.iter().map(|(_, p)| *p))?;
        let winner = &self.policy.get(first)?.0;
        Some(
            self.policy
                .iter()
                .skip(first)
                .find_map(|(action, p)| (*p == high && action == preferred).then_some(action))
                .unwrap_or(winner),
        )
    }

    /// Mass assigned to each physical action by the final draw. The result
    /// follows the query order, sums repeated proposals before normalizing,
    /// and includes zero for missing actions. With a modal decision, break
    /// ties in proposal order before projecting. This has the semantics of
    /// calling [`Self::probability_of`] for each query but only scans long
    /// proposal lists once for the whole row.
    ///
    /// Returns `None` for invalid weights. The query can be a subset and
    /// repeated queries return the same mass.
    pub fn probabilities_for(&self, selection: Selection, actions: &[A]) -> Option<Vec<f64>>
    where
        A: Eq + std::hash::Hash,
    {
        if selection == Selection::Mode {
            let weights = self.policy.iter().map(|(_, p)| *p);
            let (winner, _) = self.policy.get(Selection::mode(weights)?)?;
            return Some(actions.iter().map(|a| f64::from(a == winner)).collect());
        }
        self.sample_masses(actions, std::convert::identity)
    }

    // Group slots in proposal order. Direct policies can borrow their labels, while a simulator can return an owned action for each proposal.
    pub(crate) fn sample_masses<'a, Q, K>(
        &'a self,
        actions: &[Q],
        physical: impl Fn(&'a A) -> K,
    ) -> Option<Vec<f64>>
    where
        Q: Eq + std::hash::Hash,
        K: Eq + std::hash::Hash + Borrow<Q>,
    {
        let (_, peak) = weight_peak(self.policy.iter().map(|(_, p)| *p))?;
        // Add to the denominator in the same order as WeightScale. Both paths consume every slot once, even for a subset of actions.
        let mut mass = SampleMass::default();
        let slots = self
            .policy
            .iter()
            .map(|(candidate, p)| (physical(candidate), mass.scale(*p, peak)));
        // If either side is short, accumulate directly in query order without a second allocation. Repeated queries each receive the full sum.
        if self.policy.len().min(actions.len()) <= 16 {
            let mut row = vec![0.; actions.len()];
            for (key, scaled) in slots {
                let action: &Q = key.borrow();
                for (query, sum) in actions.iter().zip(&mut row) {
                    if query == action {
                        *sum += scaled;
                    }
                }
            }
            for sum in &mut row {
                *sum /= mass.total;
            }
            return Some(row);
        }
        let mut sums = std::collections::HashMap::with_capacity(self.policy.len());
        for (key, scaled) in slots {
            *sums.entry(key).or_insert(0.) += scaled;
        }
        Some(
            actions
                .iter()
                .map(|a| sums.get(a).map_or(0., |sum| sum / mass.total))
                .collect(),
        )
    }

    /// Sample a slot by probability, retaining the corresponding proposal even if its action repeats.
    #[must_use]
    pub fn sample(&self, rng: &mut Rng) -> Option<&A> {
        self.select(Selection::Sample, rng)
    }

    /// Execute this policy using the supplied selection. Repeated proposals remain distinct, and a tie follows proposal order.
    pub fn select(&self, selection: Selection, rng: &mut Rng) -> Option<&A> {
        let (i, _) = selection.draw(self.policy.iter().map(|&(_, p)| p), rng)?;
        Some(&self.policy.get(i)?.0)
    }

    /// Conditional probability of a physical action given this root and its proposals.
    /// The predicate groups slots representing that action, including repeated draws.
    /// This does not integrate over random trees, masks, or proposal generation.
    ///
    /// ```
    /// use arbolearn::root::{Selection, TrainingTargets};
    /// let t = TrainingTargets { policy: vec![(2, 0.3), (1, 0.4), (2, 0.3)], value: Some(0.) };
    /// let p = t.probability_of(Selection::Sample, |&a| a == 2).unwrap();
    /// assert!((p - 0.6).abs() < 1e-15);
    /// assert_eq!(t.probability_of(Selection::Mode, |&a| a == 2), Some(0.));
    /// ```
    pub fn probability_of(
        &self,
        selection: Selection,
        mut matches: impl FnMut(&A) -> bool,
    ) -> Option<f64> {
        let weights = self.policy.iter().map(|&(_, p)| p);
        match selection {
            Selection::Mode => {
                let i = Selection::mode(weights)?;
                Some(f64::from(matches(&self.policy.get(i)?.0)))
            }
            Selection::Sample => {
                let (_, peak) = weight_peak(weights)?;
                let mut mass = SampleMass::default();
                for (action, p) in &self.policy {
                    mass.add(*p, peak, matches(action));
                }
                Some(mass.probability())
            }
        }
    }
}

#[cfg(test)]
mod _tests;

#[cfg(test)]
#[test]
fn an_incumbent_only_wins_exact_ties_between_maximal_proposals() {
    let decide = |policy, action| {
        TrainingTargets {
            policy,
            value: None::<f64>,
        }
        .preferred_mode(&action)
        .copied()
    };
    assert_eq!(decide(vec![], 2), None);
    assert_eq!(decide(vec![(1, 0.), (2, 0.)], 2), None);
    for x in [f64::NAN, -1., f64::INFINITY] {
        assert_eq!(decide(vec![(1, 1.), (2, 1.), (3, x)], 2), None);
    }
    assert_eq!(decide(vec![(1, 1.), (2, 1.0f64.next_down())], 2), Some(1));
    assert_eq!(decide(vec![(1, 1.), (2, 1.)], 2), Some(2));
    assert_eq!(decide(vec![(1, 1.), (2, 1.)], 3), Some(1));
    assert_eq!(decide(vec![(2, 0.), (1, 1.), (2, 1.)], 2), Some(2));
    // Repeated proposals are distinct even when their combined mass is larger.
    assert_eq!(decide(vec![(2, 2.), (1, 3.), (2, 2.)], 2), Some(1));
}

#[cfg(test)]
#[test]
fn parallel_maxima_match_independent_greedy_policies() -> Result<(), super::Error> {
    use super::{Branch, Error, Rule};
    for a in [-f64::MAX, -2., -0., 0., 1.0f64.next_down(), 1., f64::MAX] {
        for b in [-f64::MAX, -0., 0., 1., f64::MAX] {
            let scores = [
                (1, [a, b, 1., -b]),
                (2, [b, a, a, b]),
                (1, [1., b, a, -a]),
                (3, [a, b, b, 0.]),
            ];
            for preferred in 0..4 {
                let choices = preferred_maxima(preferred, scores)?;
                for (column, choice) in choices.into_iter().enumerate() {
                    let proposals = scores.iter().map(|&(action, x)| {
                        Branch::new(action, x.get(column).copied().unwrap_or(f64::NAN))
                    });
                    let targets = Rule::GREEDY.targets(0, proposals)?;
                    assert_eq!(targets.preferred_mode(&preferred), Some(&choice));
                }
            }
        }
    }
    assert_eq!(preferred_maxima::<_, 2>(1, []), Err(Error::NoDecision));
    assert_eq!(preferred_maxima(1, [(1, [])]), Err(Error::Dimensions));
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(preferred_maxima(1, [(1, [x])]), Err(Error::NonFinite));
        let row = [(1, [2., 3.]), (2, [1., x])];
        assert_eq!(preferred_maxima(1, row), Err(Error::NonFinite));
    }
    Ok(())
}
