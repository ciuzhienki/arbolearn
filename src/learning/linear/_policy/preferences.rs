//! A Bradley--Terry comparison is a two-action policy. Each decision contributes one unit of weight spread over pairs by outcome gap.

use super::{Decision, Error, Factor, Linear, Step, solve, win_loss::binary};

type Choice<const N: usize> = ([f64; N], f64);

impl<const N: usize> Linear<N, 1> {
    /// Learn to rank actions within decisions. Each action supplies its features and a return for the player choosing the action.
    ///
    /// For each unordered pair with unequal returns, fit a two-action softmax with the higher return as the winner. Weight its cross entropy by the absolute return gap divided by the sum of such gaps in that decision. Add half `penalty` times the squared weight norm.
    /// A positive affine rescaling of all returns at one decision preserves the objective. Repeating each action equally often also preserves it.
    ///
    /// Use [`Self::predict`] to compare scores. A fitted score is relative to the alternatives and does not predict an absolute return.
    /// Fitting takes quadratic time in the action count per Newton iteration.
    /// Only a reference and normalization data are stored per root.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let root = [([0., 1.], 4.), ([1., 1.], 5.), ([2., 1.], 9.)];
    /// let ranker = Linear::fit_preferences([root.as_slice()], 0.1)?;
    /// assert!(ranker.predict([1., 1.])[0] > ranker.predict([0., 1.])[0]);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::Empty`] if no decision has unequal returns.
    /// Requires finite coordinates and returns even on forced decisions.
    /// Other errors are as for [`Self::fit_uniform_policy`].
    pub fn fit_preferences<'a>(
        roots: impl IntoIterator<Item = &'a [Choice<N>]>,
        penalty: f64,
    ) -> Result<Self, Error> {
        let regularizer = Factor::regularized(penalty)?;
        let mut groups = Vec::new();
        for root in roots {
            if let Some(group) = Group::new(root)? {
                groups.push(group);
            }
        }
        if groups.is_empty() {
            return Err(Error::Empty);
        }
        solve(&groups, penalty, regularizer, &mut [])
    }
}

fn pairs<T>(root: &[T]) -> impl Iterator<Item = (&T, &T)> {
    root.iter().enumerate().flat_map(move |(i, x)| {
        // i is the position of x in this slice.
        root.iter().take(i).map(move |y| (x, y))
    })
}

fn half_difference(a: f64, b: f64) -> f64 {
    let d = a - b;
    if d.is_finite() {
        d * 0.5
    } else {
        a * 0.5 - b * 0.5
    }
}

struct Group<'a, const N: usize> {
    root: &'a [Choice<N>],
    range: f64,
    total: f64,
}

impl<'a, const N: usize> Group<'a, N> {
    fn new(root: &'a [Choice<N>]) -> Result<Option<Self>, Error> {
        let (mut low, mut high) = (f64::MAX, f64::MIN);
        for (x, v) in root {
            if !v.is_finite() || !x.iter().all(|f| f.is_finite()) {
                return Err(Error::NonFinite);
            }
            low = low.min(*v);
            high = high.max(*v);
        }
        if low >= high {
            return Ok(None);
        }
        let mut group = Self {
            root,
            range: high - low,
            total: 0.,
        };
        // Sum normalized gaps so the largest term is one even for subnormal returns or opposite extremes near f64::MAX.
        group.total = pairs(root).map(|(x, y)| group.gap(x.1, y.1)).sum();
        Ok(Some(group))
    }

    fn gap(&self, a: f64, b: f64) -> f64 {
        if self.range.is_finite() {
            (a - b).abs() / self.range
        } else {
            half_difference(a, b).abs() / f64::MAX
        }
    }
}

impl<const N: usize> Decision<N> for Group<'_, N> {
    fn update(
        &self,
        model: &Linear<N, 1>,
        _: &mut [f64],
        mut step: Option<&mut Step<N>>,
    ) -> Result<f64, Error> {
        let mut loss = 0.;
        for ((x, a), (y, b)) in pairs(self.root) {
            let mass = self.gap(*a, *b) / self.total;
            if mass > 0. {
                // Opposite logits on half the difference give the same probabilities as the original pair of actions.
                let mut delta = *x;
                for (d, &v) in delta.iter_mut().zip(y) {
                    *d = half_difference(*d, v);
                }
                let sign = if a > b { 1. } else { -1. };
                loss += binary(model, &delta, sign, mass, step.as_deref_mut())?;
            }
        }
        Ok(loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_fit_as_repeating_binary_policies_by_regret() -> Result<(), Error> {
        let data = [([0., 2.], -1.), ([1., 2.], 0.), ([-1., 4.], 1.)];
        let [low, mid, high] = data.map(|(x, _)| x);
        let best = |winner, other| [(winner, 1.), (other, 0.)];
        let examples = [
            best(mid, low),
            best(high, low),
            best(high, low),
            best(high, mid),
        ];
        let explicit = Linear::fit_uniform_policy(examples, 4. * 0.25)?;
        let changed = data.map(|(x, y)| ([x[0] + 10., x[1] - 5.], 7. + 2. * y));
        let duplicate = changed.into_iter().chain(changed).rev().collect::<Vec<_>>();
        for root in [&data[..], &duplicate] {
            let fit = Linear::fit_preferences([root], 0.25)?;
            for ([x], [y]) in fit.weights.iter().zip(explicit.weights.iter()) {
                assert!((x - y).abs() < 1e-9, "{x} vs {y}");
            }
        }
        Ok(())
    }

    #[test]
    fn normalized_gaps_are_invariant_and_ties_have_no_weight() -> Result<(), Error> {
        let labels = |k: f64| [([1.], k), ([0.], -k), ([2.], k)];
        let tied = labels(0.);
        assert_eq!(
            Linear::fit_preferences([tied.as_slice()], 1.),
            Err(Error::Empty)
        );
        let expected = Linear::fit_preferences([labels(1.).as_slice()], 1.)?;
        for k in [f64::from_bits(1), 1e308, f64::MAX] {
            let fit = Linear::fit_preferences([labels(k).as_slice(), &tied, &[]], 1.)?;
            assert!((fit.predict([1.])[0] - expected.predict([1.])[0]).abs() < 1e-10);
        }
        for bad in [[([f64::NAN], 1.)], [([0.], f64::INFINITY)]] {
            assert_eq!(
                Linear::fit_preferences([bad.as_slice()], 1.),
                Err(Error::NonFinite)
            );
        }
        assert_eq!(
            Linear::fit_preferences([labels(1.).as_slice()], 0.),
            Err(Error::Penalty)
        );
        Ok(())
    }
}
