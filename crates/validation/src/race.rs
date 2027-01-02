//! Stop paired evaluations when the evidence or remaining budget settles the comparison.

use super::{Error, PairedGate, evidence::Evidence};
use arbolearn::rl::EpisodeStart;
use std::num::NonZeroUsize;

/// The reason a comparison finished. Only [`Self::Promote`] changes the incumbent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Evidence for an improvement beyond the required margin crossed the threshold.
    Promote,
    /// Evidence for a decrease in return crossed the same threshold.
    Decline,
    /// Even the largest possible remaining returns cannot reach the threshold.
    InsufficientBudget,
    /// All pairs were used without either threshold being reached.
    Exhausted,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contest {
    pub incumbent: usize,
    pub index: usize,
    pub pairs: usize,
    pub log_evidence: f64,
    pub log_threshold: f64,
    pub stop: Stop,
}

/// The selected controller, comparisons in order and actual episode counts per
/// controller. Scores at a stopping time can be biased. Evaluate the choice on
/// independent starts to measure performance.
#[derive(Clone, Debug, PartialEq)]
pub struct Race<T> {
    pub choice: T,
    pub index: usize,
    pub contests: Vec<Contest>,
    pub episodes: Vec<usize>,
}

impl<T> Race<T> {
    /// Incumbent index after each controller in the original order.
    ///
    /// Group the candidates by increasing search cost, with the fallback
    /// first. Taking the last index within a group gives a policy for that
    /// budget ceiling. Every prefix uses the threshold for the full list.
    pub fn incumbents(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(0).chain(self.contests.iter().map(|contest| {
            if contest.stop == Stop::Promote {
                contest.index
            } else {
                contest.incumbent
            }
        }))
    }
}

impl PairedGate {
    /// Compare frozen controllers on prefixes of the same episode stream.
    /// Return one scalar episode total per call, for example from [`EpisodeStart::evaluate`].
    /// The first controller is the fallback. A singleton requires no evaluation. A single challenger streams scores without retaining a per-episode history.
    ///
    /// The assumptions and false promotion bound of [`Self::select`] apply.
    /// A candidate can qualify on an earlier prefix even if it would fail at
    /// the full budget. A test for deterioration or an insufficient remaining
    /// budget can stop a losing comparison. Neither outcome promises that an
    /// improvement would have been detected.
    ///
    /// # Errors
    ///
    /// Rejects an empty list, a failed trial or any observed total outside
    /// the declared range. Supply the same task and time limit on every call.
    pub fn race<T, E>(
        self,
        controllers: impl IntoIterator<Item = T>,
        seed: u64,
        max_pairs: NonZeroUsize,
        mut evaluate: impl FnMut(&T, &EpisodeStart) -> Result<f64, E>,
    ) -> Result<Race<T>, Error<E>> {
        self.compare(
            controllers,
            || EpisodeStart::sequence(seed),
            max_pairs,
            |candidate, start| evaluate(candidate, &start),
        )
    }

    /// Compare controllers on the same ordered rows of a calibration set.
    /// Each row can be an episode, a position, or scores already computed
    /// by several readouts of one search. Reuse the same row for every
    /// candidate. Only requested scores are evaluated and checked.
    ///
    /// The assumptions of [`Self::select`] apply to the row order. Fix the
    /// candidate list before inspecting any rows. Use independent positions
    /// for reporting the performance of the selected controller. Repeat
    /// evaluations of the same position do not supply independent evidence.
    ///
    /// # Errors
    ///
    /// Rejects empty candidates, empty rows, failed trials and observed
    /// scores outside the declared bounds.
    pub fn race_on<T, O, E>(
        self,
        controllers: impl IntoIterator<Item = T>,
        rows: &[O],
        evaluate: impl FnMut(&T, &O) -> Result<f64, E>,
    ) -> Result<Race<T>, Error<E>> {
        let pairs = NonZeroUsize::new(rows.len()).ok_or(Error::Empty)?;
        self.compare(controllers, || rows.iter(), pairs, evaluate)
    }

    pub(super) fn compare<T, I: Iterator, E>(
        self,
        controllers: impl IntoIterator<Item = T>,
        trials: impl Fn() -> I,
        max_pairs: NonZeroUsize,
        mut evaluate: impl FnMut(&T, I::Item) -> Result<f64, E>,
    ) -> Result<Race<T>, Error<E>>
    where
        I::Item: Clone,
    {
        let controllers: Vec<_> = controllers.into_iter().collect();
        let count = controllers.len();
        let mut iter = controllers.into_iter().enumerate();
        let (_, first) = iter.next().ok_or(Error::Empty)?;
        let mut result = Race {
            choice: first,
            index: 0,
            contests: Vec::with_capacity(count - 1),
            episodes: vec![0; count],
        };
        let threshold = self.threshold(count);
        let mut incumbent = Vec::new();
        let mut challenger = Vec::new();
        let mut score = |index: usize, controller: &T, start: I::Item, episode: usize| {
            let value =
                evaluate(controller, start).map_err(|error| Error::Evaluation { index, error })?;
            if !(self.low..=self.high).contains(&value) {
                return Err(Error::OutOfRange { index, episode });
            }
            if let Some(n) = result.episodes.get_mut(index) {
                *n += 1;
            }
            Ok(value)
        };

        for (index, candidate) in iter {
            // Only a later challenger can reuse these scores. The last contest still reads the incumbent's existing prefix.
            let cache = index + 1 < count;
            let mut pairs = 0;
            challenger.clear();
            let width = self.high - self.low;
            let mut gains = Evidence::new(width, self.margin);
            let mut losses = Evidence::new(width, 0.);
            let mut stop = Stop::Exhausted;
            for (i, start) in trials().take(max_pairs.get()).enumerate() {
                if gains.best_possible(max_pairs.get() - i) < threshold {
                    stop = Stop::InsufficientBudget;
                    break;
                }
                let baseline = if let Some(&cached) = incumbent.get(i) {
                    cached
                } else {
                    let value = score(result.index, &result.choice, start.clone(), i)?;
                    if cache {
                        incumbent.push(value);
                    }
                    value
                };
                let reward = score(index, &candidate, start, i)?;
                if cache {
                    challenger.push(reward);
                }
                pairs = i + 1;
                gains.observe(reward - baseline);
                losses.observe(baseline - reward);
                if gains.log() >= threshold {
                    stop = Stop::Promote;
                    break;
                }
                if losses.log() >= threshold {
                    stop = Stop::Decline;
                    break;
                }
            }
            result.contests.push(Contest {
                index,
                incumbent: result.index,
                pairs,
                log_evidence: gains.log(),
                log_threshold: threshold,
                stop,
            });
            if stop == Stop::Promote {
                result.choice = candidate;
                result.index = index;
                std::mem::swap(&mut incumbent, &mut challenger);
            }
        }
        Ok(result)
    }
}
