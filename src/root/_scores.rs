//! Compute a root policy from borrowed slots, including one-visit sweeps.

use super::{
    _mean::mean_with_counts, Error, Player, Rng, Rule, Utility, epsilon_weights, finite,
    masked_maximum_by,
};
use crate::utility::ActionEstimate;

impl Rule {
    /// Compute the policy and expected value of visited branches in caller-owned storage.
    /// Counts only affect [`Rule::Visits`]. Repeated action labels remain separate slots.
    ///
    /// # Errors
    ///
    /// Checks the width and the requirements of [`Rule::targets`] before writing.
    pub fn write_branches<A, U: Utility>(
        self,
        player: Player,
        branches: &[super::Branch<A, U>],
        policy: &mut [f64],
    ) -> Result<U, Error> {
        self.write_slots(player, branches, None, policy, |b| b.value, |b| b.visits)
    }

    /// Fill a caller-owned policy for one visit per labeled action and return its expectation for all players. The acting player's coordinate determines the distribution. A visit rule gives uniform probabilities.
    ///
    /// # Errors
    ///
    /// Checks the player, output width, every coordinate and the rule before changing the output.
    pub fn write_sweep<A, U: Utility>(
        self,
        player: Player,
        scores: &[(A, U)],
        policy: &mut [f64],
    ) -> Result<U, Error> {
        super::BranchRule::from(self)
            .write_sweep(player, scores, None, None, policy)
            .map(|(value, _)| value)
    }

    // Different root layouts borrow the same allocation and backup. The action
    // labels never have to move, even for a sampled controller with wide slots.
    pub(super) fn write_slots<B, U: Utility>(
        self,
        player: Player,
        branches: &[B],
        critic: Option<&[B]>,
        policy: &mut [f64],
        value: impl Fn(&B) -> U,
        visits: impl Fn(&B) -> u64,
    ) -> Result<U, Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        if policy.len() != branches.len() {
            return Err(Error::Dimensions);
        }
        if self == Self::Argmax {
            let (winner, _) = checked_argmax(player, branches.iter().map(&value))?;
            let chosen = critic
                .unwrap_or(branches)
                .get(winner)
                .ok_or(Error::Dimensions)?;
            policy.fill(0.);
            *policy.get_mut(winner).ok_or(Error::Dimensions)? = 1.;
            return Ok(value(chosen));
        }
        self.allocate(player, branches, policy, &value, &visits)?;
        Ok(mean_with_counts(
            policy
                .iter()
                .zip(critic.unwrap_or(branches))
                .map(|(&p, b)| (p, value(b))),
            (self == Self::Visits).then(|| branches.iter().map(&visits)),
        ))
    }

    // Validate all coordinates and counts before touching caller-owned storage.
    // A sweep is the same allocation as a root with one visit per slot.
    fn allocate<B, U: Utility>(
        self,
        player: Player,
        branches: &[B],
        policy: &mut [f64],
        value: impl Fn(&B) -> U,
        visits: impl Fn(&B) -> u64,
    ) -> Result<(), Error> {
        let by_visits = self == Self::Visits;
        let mut total = 0_u128;
        for b in branches {
            if !finite(value(b)) {
                return Err(Error::NonFinite);
            }
            if by_visits {
                total += u128::from(visits(b));
            }
        }
        self.validate(branches.len())?;
        if by_visits {
            if total == 0 {
                return Err(Error::NoVisits);
            }
            let mut probability = super::_visits::probabilities(total);
            for (p, b) in policy.iter_mut().zip(branches) {
                *p = probability(visits(b));
            }
            return Ok(());
        }
        for (p, b) in policy.iter_mut().zip(branches) {
            *p = value(b).of(player);
        }
        self.normalize(policy, branches.len())
    }

    /// Replace one finite score per legal action with its probability under this rule. Use this to turn policy logits into a prior with `Boltzmann(1.)` when a separate critic predicts the state value. As in [`Self::expected`], each score counts as one visit.
    ///
    /// # Errors
    ///
    /// Rejects invalid rules, empty input, and non-finite scores without changing the input.
    pub fn normalize_scores(self, scores: &mut [f64]) -> Result<(), Error> {
        self.validate(scores.len())?;
        check_critic(scores, None)?;
        if self == Self::Visits {
            let mass = 1. / scores.len() as f64;
            scores.fill(mass);
            return Ok(());
        }
        self.normalize(scores, scores.len())
    }

    /// Back up a level with one score per eligible action and one visit per score. Visits are uniform here. For an actual count or mask vector use [`Self::write_targets`].
    ///
    /// No allocation for greedy or epsilon-greedy, or for rows up to 64 scores.
    ///
    /// # Errors
    ///
    /// Requires a nonempty list of finite scores and a rule valid for that width.
    pub fn expected(self, scores: &[f64]) -> Result<f64, Error> {
        if self.is_greedy() {
            maximum(scores)
        } else {
            Ok(self.read_sweep(scores, None)?.value)
        }
    }

    /// Choose using `scores` and value the same actions with `critic`. Each slot counts as one visit. The first maximum and a uniform split of tied maxima may have different values.
    ///
    /// ```
    /// use arbolearn::root::Rule;
    /// let scores = [1., 1.];
    /// let critic = [-4., 12.];
    /// assert_eq!(Rule::Argmax.expected_with(&scores, &critic), Ok(-4.));
    /// assert_eq!(Rule::GREEDY.expected_with(&scores, &critic), Ok(4.));
    /// ```
    ///
    /// # Errors
    ///
    /// The two rows must have the same nonzero length and only finite entries. The rule must be valid for that width.
    pub fn expected_with(self, scores: &[f64], critic: &[f64]) -> Result<f64, Error> {
        self.expected_masked(scores, Some(critic), None, None)
    }

    /// Read the expectation from a masked action row without retaining its policy.
    /// Scores determine the probabilities, including when a second table supplies
    /// the payoffs. Visits and eligibility follow [`Self::write_targets`].
    /// Greedy and first-maximum lookups need no policy buffer, even with a separate critic.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::write_targets_with`]. Every supplied column must
    /// match the score width. Even a zero-weight legal critic entry must be finite.
    pub fn expected_masked(
        self,
        scores: &[f64],
        critic: Option<&[f64]>,
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
    ) -> Result<f64, Error> {
        let n = scores.len();
        if critic.is_some_and(|q| q.len() != n)
            || visits.is_some_and(|x| x.len() != n)
            || legal.is_some_and(|m| m.len() != n)
        {
            return Err(Error::Dimensions);
        }
        if self.is_greedy() {
            if let Some(q) = critic {
                return if self == Self::Argmax {
                    selected(scores, Some(q), legal).map(|(_, v)| v)
                } else {
                    super::_winner::shared(scores, q, legal, None)
                };
            }
            return match legal {
                Some(mask) => masked_maximum_by(scores, mask, |&x, &on| (x, on)),
                None => maximum(scores),
            };
        }
        with_policy(n, |p| match critic {
            Some(q) => self.write_targets_with(scores, q, visits, legal, p),
            None => self.write_targets(scores, visits, legal, p),
        })
    }

    /// Read Q, its probability and the expectation of the same sweep as [`Self::expected`]. A slot refers to the position in the legal list. [`Self::Argmax`] selects the first tied maximum. [`Self::GREEDY`] shares the mass.
    /// The probability follows [`Self::sample_scores`]. Epsilon-greedy uses
    /// its two-stage marginal. A weighted draw normalizes the stored row
    /// as in [`super::Selection::Sample`].
    ///
    /// # Errors
    ///
    /// Checks the scores and rule and rejects an out-of-range slot.
    pub fn action_estimate(self, scores: &[f64], slot: usize) -> Result<ActionEstimate, Error> {
        self.read_sweep(scores, Some(slot))
    }

    /// Sample a slot and return its marginal probability under a one-visit sweep. Epsilon-greedy draws the exploration event before sampling a uniform rank. The probability includes both ways to select a tied maximum.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::expected`]. For positive epsilon the uniform component per slot must remain positive in `f64`. On error the random stream has not advanced.
    pub fn sample_scores(self, scores: &[f64], rng: &mut Rng) -> Result<(usize, f64), Error> {
        if self == Self::Argmax {
            return Ok((argmax(scores)?.0, 1.));
        }
        if let Self::EpsilonGreedy(epsilon) = self {
            self.validate_sampling(scores.len())?;
            let best = maximum(scores)?;
            let ties = scores.iter().filter(|&&q| q == best).count();
            let explore = rng.bernoulli(epsilon);
            let rank = rng
                .index(if explore { scores.len() } else { ties })
                .ok_or(Error::NoDecision)?;
            let (i, &q) = scores
                .iter()
                .enumerate()
                .filter(|&(_, &q)| explore || q == best)
                .nth(rank)
                .ok_or(Error::NoDecision)?;
            let (low, high) = epsilon_weights(epsilon, scores.len(), ties);
            return Ok((i, if q == best { high } else { low }));
        }
        self.with_weights(scores, |policy| {
            super::Selection::Sample
                .draw(policy.iter().copied(), rng)
                .ok_or(Error::NoDecision)
        })
    }

    fn read_sweep(self, scores: &[f64], slot: Option<usize>) -> Result<ActionEstimate, Error> {
        self.validate(scores.len())?;
        let q = match slot {
            Some(i) => *scores.get(i).ok_or(Error::Dimensions)?,
            None => 0.,
        };
        if self == Self::Argmax {
            let (index, value) = argmax(scores)?;
            return Ok(ActionEstimate {
                value,
                q,
                probability: f64::from(slot == Some(index)),
            });
        }
        if let Self::EpsilonGreedy(epsilon) = self {
            let best = maximum(scores)?;
            let ties = scores.iter().filter(|&&x| x == best).count();
            let (low, high) = epsilon_weights(epsilon, scores.len(), ties);
            let weight = |x| if x == best { high } else { low };
            let probability = slot.map_or(0., |_| weight(q));
            // Generate the same policy as normalize without allocating a
            // row. Retain its cancellation and overflow checks as well.
            let value = if epsilon == 0. {
                best
            } else {
                super::policy_mean(scores.iter().map(|&x| (weight(x), x)))
            };
            return Ok(ActionEstimate {
                value,
                q,
                probability,
            });
        }
        with_policy(scores.len(), |policy| {
            let value = self.write_targets(scores, None, None, policy)?;
            Ok(ActionEstimate {
                value,
                q,
                probability: match slot {
                    Some(i) => super::Selection::Sample
                        .probability(policy.iter().copied(), i)
                        .ok_or(Error::NoDecision)?,
                    None => 0.,
                },
            })
        })
    }

    fn with_weights<T>(
        self,
        scores: &[f64],
        read: impl FnOnce(&[f64]) -> Result<T, Error>,
    ) -> Result<T, Error> {
        with_policy(scores.len(), |policy| {
            self.fill_weights(scores, None, None, policy)?;
            read(policy)
        })
    }
}

// The buffer is temporary and never escapes the call. Large roots still
// scale with their actual support without a fixed upper bound.
pub(crate) fn with_policy<T>(slots: usize, read: impl FnOnce(&mut [f64]) -> T) -> T {
    with_policy_in(slots, &mut Vec::new(), read)
}

// A series of wide roots can reuse a single overflow allocation. The reader
// must overwrite every slot before reading any of the previous root's weights.
pub(crate) fn with_policy_in<T>(
    slots: usize,
    overflow: &mut Vec<f64>,
    read: impl FnOnce(&mut [f64]) -> T,
) -> T {
    with_scratch::<64, _>(slots, overflow, read)
}

pub(super) fn with_scratch<const N: usize, T>(
    slots: usize,
    overflow: &mut Vec<f64>,
    read: impl FnOnce(&mut [f64]) -> T,
) -> T {
    let mut local = [0.; N];
    if let Some(row) = local.get_mut(..slots) {
        read(row)
    } else {
        overflow.resize(slots, 0.);
        read(overflow)
    }
}

pub(super) fn check_critic(critic: &[f64], legal: Option<&[bool]>) -> Result<(), Error> {
    let valid = match legal {
        Some(mask) => critic
            .iter()
            .zip(mask)
            .fold(true, |ok, (q, &on)| ok & (!on | q.is_finite())),
        None => critic.iter().fold(true, |ok, q| ok & q.is_finite()),
    };
    if valid { Ok(()) } else { Err(Error::NonFinite) }
}

fn argmax(values: &[f64]) -> Result<(usize, f64), Error> {
    checked_argmax(0, values.iter().copied())
}

// Read a complete legal row once. Every coordinate must be finite, even
// for losing actions. A tie keeps the first slot in observation order.
pub(crate) fn checked_argmax<U: Utility>(
    player: Player,
    values: impl Iterator<Item = U>,
) -> Result<(usize, f64), Error> {
    if player >= U::PLAYERS {
        return Err(Error::NoDecision);
    }
    let scores = values.enumerate().map(|(i, value)| {
        if finite(value) {
            Ok((i, value.of(player)))
        } else {
            Err(Error::NonFinite)
        }
    });
    super::try_first_max(scores)?.ok_or(Error::NoDecision)
}

fn maximum(values: &[f64]) -> Result<f64, Error> {
    if values.is_empty() {
        return Err(Error::NoDecision);
    }
    if !values.iter().fold(true, |valid, x| valid & x.is_finite()) {
        return Err(Error::NonFinite);
    }
    let top = super::best(values);
    // A lane reduction reorders ties. Only equal zeroes can differ in bits.
    if top == 0. {
        return values
            .iter()
            .copied()
            .find(|&x| x == 0.)
            .ok_or(Error::NoDecision);
    }
    Ok(top)
}

// Dimensions are checked by the dense or value-only entry point.
pub(super) fn selected(
    scores: &[f64],
    critic: Option<&[f64]>,
    legal: Option<&[bool]>,
) -> Result<(usize, f64), Error> {
    if let Some(mask) = legal {
        return super::_winner::first(scores, critic.unwrap_or(scores), mask);
    }
    let peak = maximum(scores)?;
    if let Some(q) = critic {
        check_critic(q, None)?;
    }
    let a = scores
        .iter()
        .position(|&x| x == peak)
        .ok_or(Error::NoDecision)?;
    critic
        .unwrap_or(scores)
        .get(a)
        .map(|&v| (a, v))
        .ok_or(Error::NoDecision)
}

#[cfg(feature = "rl")]
impl super::BranchRule {
    // Fit a distribution to the positive slots of a sweep. Keep elite weights in units of one candidate so their moments can be accumulated before a single division by k.
    pub(crate) fn fit_weights<'a, A>(
        self,
        scores: &[f64],
        actions: &'a [A],
        mut add: impl FnMut(f64, f64, &'a A),
    ) -> Result<f64, Error> {
        if scores.len() != actions.len() {
            return Err(Error::Dimensions);
        }
        if let Self::Weighted(rule @ Rule::Elite(k)) = self {
            rule.validate(scores.len())?;
            check_critic(scores, None)?;
            let elite = super::Elite::select(scores, k);
            for (&q, a) in scores.iter().zip(actions) {
                let weight = elite.weight(q);
                if weight > 0. {
                    add(q, weight, a);
                }
            }
            return Ok(k as f64);
        }
        let mut collect = |weights: &[f64]| {
            let terms = scores
                .iter()
                .zip(actions)
                .zip(weights)
                .map(|((&q, a), &p)| {
                    if p > 0. {
                        add(q, p, a);
                    }
                    p
                });
            Ok(super::ordered_sum(terms))
        };
        match self {
            Self::Weighted(rule) => rule.with_weights(scores, collect),
            Self::Prior(update) => with_policy(scores.len(), |prior| {
                prior.fill(1.);
                with_policy(scores.len(), |weights| {
                    update.write_targets(scores, prior, weights)?;
                    collect(weights)
                })
            }),
        }
    }
}
