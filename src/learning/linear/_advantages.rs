//! Fit differences within each decision while giving each root equal weight.

use super::{Error, Linear};

type Action<const N: usize, const M: usize> = ([f64; N], [f64; M]);

impl<const N: usize, const M: usize> Linear<N, M> {
    /// Learn relative action scores from groups of `(features, payoff)` pairs.
    /// A group is one decision, such as the valued branches of a search root.
    /// Use [`Self::predict`] to rank actions of the same decision. An absolute
    /// state value still needs a separate baseline.
    ///
    /// For each root, subtract the mean feature vector and the mean payoff
    /// from every action. Minimize the sum of per-root mean squared errors
    /// plus `penalty` times the squared norm of the weights. Equivalently,
    /// fit all unordered action differences, each scaled by `1 / actions`.
    /// Doubling every slot in one root leaves its influence unchanged.
    ///
    /// The fit uses one pass and the same working space as [`Self::fit`].
    /// Use features known when choosing a move. Keep the labels of test
    /// positions separate from the roots supplied here.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// use arbolearn::root::Rule;
    /// let first = [([1.], [21.]), ([2.], [23.])];
    /// let second = [([0.], [-5.]), ([1.], [-3.])];
    /// let ranker = Linear::fit_advantages([first.as_slice(), second.as_slice()], 0.5)?;
    /// let scores = [[4.], [1.]].map(|x| ranker.predict(x)[0]);
    /// assert!(scores[0] > scores[1]);
    /// let action = Rule::Argmax.action_estimate(&scores, 0)?;
    /// assert_eq!(action.probability, 1.);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Empty and forced roots provide no comparisons. Return [`Error::Empty`]
    /// if none remain. Check every supplied coordinate, including forced
    /// actions. Other errors are as for [`Self::fit`].
    pub fn fit_advantages<'a>(
        roots: impl IntoIterator<Item = &'a [Action<N, M>]>,
        penalty: f64,
    ) -> Result<Self, Error> {
        Self::fit_rows(roots.into_iter().flat_map(contrasts), penalty)
    }
}

// For k preceding slots the centered sum of squares grows by
// k/(k+1) times the squared difference from their mean. Apply the
// square root of this factor to features and labels before QR.
fn contrasts<const N: usize, const M: usize>(
    root: &[Action<N, M>],
) -> impl Iterator<Item = Result<Action<N, M>, Error>> + '_ {
    let mut mean = ([0.; N], [0.; M]);
    let width = root.len() as f64;
    root.iter()
        .copied()
        .enumerate()
        .filter_map(move |(i, (mut x, mut y))| {
            if !x.iter().chain(&y).all(|v| v.is_finite()) {
                return Some(Err(Error::NonFinite));
            }
            if i == 0 {
                mean = (x, y);
                return None;
            }
            let fraction = 1. / (i + 1) as f64;
            let scale = ((1. - fraction) / width).sqrt();
            let center = mean.0.iter_mut().chain(&mut mean.1);
            for (slot, avg) in x.iter_mut().chain(&mut y).zip(center) {
                let d = *slot - *avg;
                if d.is_finite() {
                    *avg += fraction * d;
                    *slot = d * scale;
                } else {
                    // Opposite finite extremes can differ by more than MAX.
                    let value = *slot;
                    *slot = value * scale - *avg * scale;
                    *avg = (1. - fraction) * *avg + fraction * value;
                }
            }
            Some(Ok((x, y)))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_explicit_pairs_across_uneven_roots() -> Result<(), Error> {
        let mut roots = vec![
            vec![([1., 2., 0.], [7., 4.]), ([2., 4., 3.], [5., 9.])],
            vec![
                ([0., -2., 3.], [7., 0.]),
                ([2., 7., 2.], [4., -1.]),
                ([1., -1., 4.], [9., 4.]),
            ],
            vec![([1., 7., 2.], [1e30, -1e30])],
            vec![],
        ];
        let mut pairs = Vec::new();
        for root in &roots {
            let n = root.len() as f64;
            for (i, (x, y)) in root.iter().enumerate() {
                for (a, b) in &root[..i] {
                    pairs.push((
                        std::array::from_fn(|j| (x[j] - a[j]) / n),
                        std::array::from_fn(|j| (y[j] - b[j]) / n),
                    ));
                }
            }
        }
        for penalty in [0.1, 1., 100.] {
            let expected = Linear::<3, 2>::fit(pairs.iter().copied(), penalty)?;
            for _ in 0..2 {
                let model = Linear::fit_advantages(roots.iter().map(Vec::as_slice), penalty)?;
                for (a, b) in expected
                    .weights()
                    .iter()
                    .flatten()
                    .zip(model.weights().iter().flatten())
                {
                    assert!((a - b).abs() < 1e-11, "{a} vs {b}");
                }
                for root in &mut roots {
                    root.reverse();
                    root.extend_from_within(..);
                    for (xs, ys) in root {
                        for x in xs {
                            *x -= 10.;
                        }
                        for y in ys {
                            *y += 20.;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_root_needs_two_actions_and_finite_values() {
        let only = [([1.], [7.])];
        assert_eq!(
            Linear::fit_advantages([only.as_slice(), &[]], 1.),
            Err(Error::Empty)
        );
        let invalid = [([f64::NAN], [0.])];
        assert_eq!(
            Linear::fit_advantages([invalid.as_slice()], 1.),
            Err(Error::NonFinite)
        );
        let extremes = [([-1.], [-f64::MAX]), ([1.], [f64::MAX])];
        let model = Linear::fit_advantages([extremes.as_slice()], 1.).unwrap();
        assert!((model.predict([1.])[0] / f64::MAX - 0.5).abs() < 1e-15);
        assert_eq!(
            Linear::fit_advantages([extremes.as_slice()], 0.),
            Err(Error::Penalty)
        );
    }
}
