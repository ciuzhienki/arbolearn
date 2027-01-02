//! Validate complete skill libraries, individual skills or primitive commands on held-out cases.

use super::{Demonstration, Invalid, Skill, Skills, returns};
use crate::root::{Samples, try_first_max};

impl<S: Ord + Clone, A: Ord + Clone> Skills<S, A> {
    // Keep each fit's own ID set while the validation callback examines it. Both fits consume a prefix of the same slots, so the larger set covers both.
    fn alternatives(paths: &[Demonstration<S, A>], slots: &[A]) -> Result<[Self; 3], Invalid> {
        let primitives = Self::primitives(paths)?;
        let original = Self::fit(paths, slots.iter().cloned(), false, primitives.clone())?;
        let mut route = Self::fit(paths, slots.iter().cloned(), true, primitives)?;
        if original.entries == route.entries {
            route.entries.clear();
        }
        let reserved = if original.reserved.len() >= route.reserved.len() {
            &original.reserved
        } else {
            &route.reserved
        };
        let fallback = Self {
            entries: Vec::new(),
            reserved: reserved.clone(),
        };
        Ok([fallback, original, route])
    }

    /// Fit the three root slots of [`Self::discover_validated`] for custom evaluation. The slots are the primitive fallback, [`Self::discover`], and a split that ignores closed walks when counting entrances. A duplicate of the original leaves the last slot empty. Skip empty proposals when allocating cases.
    ///
    /// Compare complete libraries. The same ID can name different behavior in two slots. Every result reserves IDs used by either fit, even the fallback. With hard per-case limits, [`crate::root::BoundedReturns`] can certify the winning slot before all rollouts finish. Put the fallback first in a tie.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::discover`] errors from either fit.
    pub fn discovery_menu(
        paths: &[Demonstration<S, A>],
        slots: &[A],
    ) -> Result<[Self; 3], Invalid> {
        let [fallback, mut original, mut route] = Self::alternatives(paths, slots)?;
        for candidate in [&mut original, &mut route] {
            if candidate.reserved.len() < fallback.reserved.len() {
                candidate.reserved.clone_from(&fallback.reserved);
            }
        }
        Ok([fallback, original, route])
    }

    /// Compare two ways of splitting the same paths into skills. The alternative ignores entrances due to closed walks when detecting junctions. Both fits keep command conflicts, endpoints and the complete histories, including failures.
    ///
    /// Supply shuffled held-out cases for one task. For each case write the gain of deploying the whole candidate library over a paired fallback into the matching output slot. Distinct nonempty candidates split the cases in order, with the extra case going to [`Self::discover`]. A single candidate gets all cases. The largest positive mean wins, preferring the original split on ties. Otherwise the returned library is empty. IDs used by either fit stay reserved.
    ///
    /// This selects on noisy estimates. Use separate cases to measure final quality.
    ///
    /// # Errors
    ///
    /// Propagates fitting and evaluation errors. Rejects missing gains and gains outside the finite range.
    pub fn discover_validated<T, E: From<Invalid>>(
        paths: &[Demonstration<S, A>],
        slots: &[A],
        cases: &[T],
        mut evaluate: impl FnMut(&Self, &[T], &mut [f64]) -> Result<(), E>,
    ) -> Result<Self, E> {
        let [mut fallback, original, route] = Self::alternatives(paths, slots)?;
        let split = if original.entries.is_empty() {
            0
        } else if route.entries.is_empty() {
            cases.len()
        } else {
            cases.len().div_ceil(2)
        };
        let (left, right) = cases.split_at(split);
        let scores = [(original, left), (route, right)]
            .into_iter()
            .map(|(candidate, batch)| {
                let score = if batch.is_empty() || candidate.entries.is_empty() {
                    0.
                } else {
                    let mut gains = vec![f64::NAN; batch.len()];
                    evaluate(&candidate, batch, &mut gains)?;
                    advantage(gains)?
                };
                Ok::<_, E>((candidate.entries, score))
            });
        let baseline = std::iter::once(Ok((Vec::new(), 0.)));
        if let Some((entries, _)) = try_first_max(baseline.chain(scores))? {
            fallback.entries = entries;
        }
        Ok(fallback)
    }

    /// Fit initiation and early stopping on one target task. For each command supply paired advantages of taking that primitive over returning control now. Bootstrap both branches with the same fallback policy. Signed gains can include the cost of further computation.
    ///
    /// Keep a command only with positive mean advantage. At any rejected or untested key a running option hands control back, even before its original goal. Starts shrink to the surviving commands. A skill without a start retires. Goal labels stay unchanged for measuring successful completion.
    ///
    /// Call this after composing candidates and before measuring final performance. A local advantage estimate can be noisy and gives no guarantee on the return of the entire option. As in [`Self::validated`], the source library remains available for other tasks.
    ///
    /// # Errors
    ///
    /// Rejects a gain outside the finite range and forwards evaluation errors.
    pub fn refined<I: IntoIterator<Item = f64>, E: From<Invalid>>(
        &self,
        mut evaluate: impl FnMut(&Skill<S, A>, &S, &A) -> Result<I, E>,
    ) -> Result<Self, E> {
        let mut target = self.clone();
        for (source, skill) in self.entries.iter().zip(&mut target.entries) {
            for (key, action) in &source.policy {
                if advantage(evaluate(source, key, action)?)? <= 0. {
                    skill.policy.remove(key);
                    skill.starts.remove(key);
                }
            }
        }
        target.entries.retain(|skill| !skill.starts.is_empty());
        Ok(target)
    }

    /// Return a new library for one task. Compare each current skill to a fallback on held-out starts. Retain only skills with positive mean paired improvement. Missing evidence also retires a skill. Surviving IDs stay fixed. The score may include measured cost.
    ///
    /// The callback sees the actual controller in this snapshot. Evaluate it afresh. A numeric action ID can refer to different policies across fits. Keep different target tasks in separate calls to prevent averaging away a loss on one task with gains on another.
    ///
    /// # Errors
    ///
    /// Rejects a gain outside the finite range and forwards evaluation errors.
    pub fn validated<I: IntoIterator<Item = f64>, E: From<Invalid>>(
        &self,
        mut evaluate: impl FnMut(&Skill<S, A>) -> Result<I, E>,
    ) -> Result<Self, E> {
        let mut entries = Vec::new();
        for skill in &self.entries {
            if advantage(evaluate(skill)?)? > 0. {
                entries.push(skill.clone());
            }
        }
        Ok(Self {
            entries,
            reserved: self.reserved.clone(),
        })
    }
}

fn advantage(gains: impl IntoIterator<Item = f64>) -> Result<f64, Invalid> {
    let mut total = Samples::new();
    let mut count = 0;
    for gain in gains {
        total.add(returns::finite(gain).map_err(Invalid::Return)?);
        count += 1;
    }
    Ok(if count == 0 { 0. } else { total.average(count) })
}
