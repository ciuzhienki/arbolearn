//! Select a controller or checkpoint on matching validation episodes.

use super::{PairError, Report};
use crate::root::{self, Branch, TrainingTargets};
use std::fmt;

/// A chosen controller and the observed mean return of every candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Selection<T> {
    pub choice: T,
    /// Zero-based position in the supplied iterator.
    pub index: usize,
    /// The winner's validation data. Measure the chosen controller on new starts for a test score.
    pub report: Report,
    /// Mean validation returns in candidate order.
    pub means: Vec<f64>,
}

impl<T> Selection<T> {
    /// Treat a controller as the first decision and its complete evaluation
    /// episodes as visits to that branch. All controllers had the same number
    /// of trials. Actions are indices in the original candidate order.
    pub fn branches(&self) -> impl ExactSizeIterator<Item = Branch<usize>> + '_ {
        let visits = self.report.episodes().len() as u64;
        self.means
            .iter()
            .enumerate()
            .map(move |(action, &value)| Branch {
                action,
                value,
                visits,
            })
    }

    /// Read a policy and value from the observed returns. [`root::Rule::Argmax`]
    /// matches [`select_by_return`], including the first tie. [`root::Rule::Visits`]
    /// assigns equal mass. These targets use all candidate means, even if a
    /// separate validation test kept a different controller. Prior updates
    /// give each controller the same reference mass.
    ///
    /// # Errors
    ///
    /// Propagates the checks in [`root::BranchRule::targets`].
    pub fn targets_with(
        &self,
        rule: impl Into<root::BranchRule>,
    ) -> Result<TrainingTargets<usize>, root::Error> {
        rule.into().targets(0, self.branches())
    }
}

/// No candidates or an invalid comparison. Indices start at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionError<E> {
    Empty,
    /// The candidate count, allocation or paired readout was invalid.
    #[cfg(feature = "search")]
    Schedule(crate::sampled::Error),
    Evaluation {
        index: usize,
        error: E,
    },
    Incompatible {
        index: usize,
        error: PairError,
    },
}

impl<E: fmt::Debug> fmt::Display for SelectionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("expected at least one candidate"),
            #[cfg(feature = "search")]
            Self::Schedule(error) => write!(f, "validation schedule failed ({error})"),
            Self::Evaluation { index, error } => write!(f, "candidate {index} failed ({error:?})"),
            Self::Incompatible { index, error } => write!(
                f,
                "candidate {index} has incompatible validation data ({error})"
            ),
        }
    }
}

impl<E: fmt::Debug> std::error::Error for SelectionError<E> {}

/// Score a sequence of frozen candidates with [`super::evaluate`] or [`super::evaluate_batch`]. The highest mean undiscounted return wins. Put cheaper candidates first to favor them in exact ties.
///
/// Use identical tasks and resets for each call. The reports can verify the seed, episode count, and time limit. Only the caller can check that the task and reset distribution agree. Keep the final evaluation independent of this comparison.
///
/// # Errors
///
/// Stops at the first evaluation failure or incompatible report. Rejects an empty iterator.
pub fn select_by_return<T, E>(
    candidates: impl IntoIterator<Item = T>,
    mut validate: impl FnMut(&T) -> Result<Report, E>,
) -> Result<Selection<T>, SelectionError<E>> {
    let mut best: Option<(T, usize, Report)> = None;
    let mut means = Vec::new();
    for (index, candidate) in candidates.into_iter().enumerate() {
        let report =
            validate(&candidate).map_err(|error| SelectionError::Evaluation { index, error })?;
        let score = report.mean_reward();
        means.push(score);
        if let Some((_, _, leader)) = &best {
            report
                .check_protocol(leader)
                .map_err(|error| SelectionError::Incompatible { index, error })?;
            if score <= leader.mean_reward() {
                continue;
            }
        }
        best = Some((candidate, index, report));
    }
    let (choice, index, report) = best.ok_or(SelectionError::Empty)?;
    Ok(Selection {
        choice,
        index,
        report,
        means,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{_evaluation::report, End, Episode};
    use crate::root::Rule;

    fn trial(seed: u64, score: f64) -> Report {
        report(
            vec![Episode {
                reward: score,
                steps: 1,
                end: End::Terminated,
            }],
            seed,
            8,
        )
    }

    #[test]
    fn selection_retains_the_first_tie_and_the_validation_scores_in_order() {
        let choices = vec![String::from("a"), String::from("bb"), String::from("cc")];
        let result =
            select_by_return(choices, |s| Ok::<_, ()>(trial(1, s.len() as f64 - 10.0))).unwrap();
        assert_eq!(result.choice, "bb");
        assert_eq!(result.index, 1);
        assert_eq!(result.report.mean_reward(), -8.0);
        assert_eq!(result.means, [-9.0, -8.0, -8.0]);
    }

    #[test]
    fn permuting_the_wins_keeps_the_first_budget_and_the_exact_tie() {
        let selected = select_by_return([8, 32], |&budget| {
            let wins = if budget == 8 {
                [0., 0., 1.]
            } else {
                [1., 0., 0.]
            };
            Ok::<_, ()>(report(
                wins.map(|reward| Episode {
                    reward,
                    steps: 1,
                    end: End::Terminated,
                })
                .into(),
                7,
                1,
            ))
        })
        .unwrap();
        assert_eq!(selected.means, [1. / 3.; 2]);
        assert_eq!(selected.choice, 8);
        assert_eq!(
            selected.targets_with(Rule::Argmax).unwrap().policy,
            [(0, 1.), (1, 0.)]
        );
        assert_eq!(
            selected.targets_with(Rule::GREEDY).unwrap().policy,
            [(0, 0.5), (1, 0.5)]
        );
    }

    #[test]
    fn whole_episodes_form_equal_visit_branches_in_controller_order() {
        let selected = select_by_return([1., 3., 3., -1.], |&r| {
            Ok::<_, ()>(report(
                vec![
                    Episode {
                        reward: r,
                        steps: 1,
                        end: End::Terminated,
                    };
                    5
                ],
                11,
                2,
            ))
        })
        .unwrap();
        assert_eq!(selected.index, 1);
        assert!(selected.branches().all(|b| b.visits == 5));
        let top = selected.targets_with(Rule::Argmax).unwrap();
        assert_eq!(top.policy, [(0, 0.), (1, 1.), (2, 0.), (3, 0.)]);
        assert_eq!(top.value, Some(3.));
        assert_eq!(
            selected.targets_with(Rule::GREEDY).unwrap().policy,
            [(0, 0.), (1, 0.5), (2, 0.5), (3, 0.)]
        );
        assert_eq!(
            selected.targets_with(Rule::Visits).unwrap().value,
            Some(1.5)
        );
        assert!(selected.targets_with(Rule::Elite(5)).is_err());
        let scores = crate::rl::control::Scores {
            player: 0,
            values: selected.means.iter().copied().enumerate().collect(),
        };
        for rule in [
            root::PriorUpdate::new(1.),
            root::PriorUpdate::reverse_kl(1.),
        ] {
            let update = rule.with_value(root::PriorValue::Soft).with_max_kl(0.07);
            let labels = selected.targets_with(update).unwrap();
            let want = root::prior_targets(0, selected.branches(), &[1.; 4], update).unwrap();
            assert_eq!(labels, want);
            assert_eq!(scores.targets_with(update).unwrap(), want);
            assert_eq!(scores.clone().into_targets(update).unwrap(), want);
        }
    }

    #[test]
    fn an_invalid_comparison_never_returns_a_partial_winner() {
        assert_eq!(
            select_by_return(0..0, |_| Err(())),
            Err(SelectionError::Empty)
        );
        let bad = select_by_return([1, 2, 3], |&seed| {
            assert!(seed < 3);
            Ok::<_, ()>(trial(seed, 1.0))
        });
        assert_eq!(
            bad,
            Err(SelectionError::Incompatible {
                index: 1,
                error: PairError::Seed
            })
        );
        let failure = select_by_return([1, 2, 3], |&n| {
            assert!(n < 3);
            if n == 2 {
                Err("lost worker")
            } else {
                Ok(trial(11, 0.0))
            }
        });
        assert_eq!(
            failure,
            Err(SelectionError::Evaluation {
                index: 1,
                error: "lost worker"
            })
        );
    }
}
