//! Reuse one decision per replay row across overlapping learning windows.

use super::{
    BatchError, BatchPolicy, Decision, Infallible, NonZeroU64, PrioritizedTrainer, PrioritySample,
    ReanalysisError, ReplayTrainer, reanalyze_in_batches,
};
use crate::rl::{Sequence, Transition};
use std::num::NonZeroUsize;
use std::ops::Range;

/// Fresh supervision for a batch of sampled sequences. Overlapping steps
/// share the decision from a single teacher evaluation. The learner still fits
/// every draw with its own history and importance weight.
#[derive(Debug)]
pub struct SequenceLabels<L> {
    labels: Vec<L>,
    draws: Vec<(usize, Range<usize>)>,
}

impl<L> SequenceLabels<L> {
    /// One label per selected replay row, oldest first. Excludes context.
    pub fn unique(&self) -> &[L] {
        &self.labels
    }

    /// Number of sampled windows, including repeated starts.
    pub fn len(&self) -> usize {
        self.draws.len()
    }

    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// Return labels in step order for a sequence from this update.
    /// Checks the draw number, replay start and learning length. Keep
    /// the original batch alongside these labels. The same offsets in
    /// another buffer or after an overwrite can refer to different rows.
    pub fn get<T>(&self, draw: usize, window: &Sequence<'_, T>) -> Option<&[L]> {
        let (start, range) = self.draws.get(draw)?;
        if *start != window.start() || range.len() != window.steps().len() {
            return None;
        }
        self.labels.get(range.clone())
    }

    /// Convert each distinct decision once, retaining the draw order.
    ///
    /// # Errors
    ///
    /// Stops at the first conversion error.
    pub fn try_map<M, E>(self, f: impl FnMut(L) -> Result<M, E>) -> Result<SequenceLabels<M>, E> {
        Ok(SequenceLabels {
            labels: self.labels.into_iter().map(f).collect::<Result<_, _>>()?,
            draws: self.draws,
        })
    }
}

type Refreshed<A, I, E> = Result<SequenceLabels<Decision<A, I>>, BatchError<Infallible, E>>;

pub(super) fn refresh<'a, T: 'a, S: Clone + 'a, P: BatchPolicy<S>>(
    teacher: &mut P,
    windows: impl ExactSizeIterator<Item = &'a Sequence<'a, T>>,
    root: impl Fn(&T) -> (u64, &S),
    limit: Option<NonZeroUsize>,
) -> Refreshed<P::Action, P::Info, P::Error> {
    // Repeated starts can outnumber the distinct rows. Store one reference per selected row and prepare seeds only as each teacher batch requests them.
    let mut rows = Vec::new();
    let draws = crate::rl::_replay::visit_windows(
        windows,
        |window| window.steps().len(),
        |_, row, _| rows.push(row),
    );
    Ok(SequenceLabels {
        labels: reanalyze_in_batches(teacher, rows.into_iter().map(root), limit)?,
        draws,
    })
}

impl<O, A, U, I> ReplayTrainer<Transition<O, A, U, I>> {
    /// Sample as in [`Self::update_sequences`] and refresh every selected
    /// step with a batch teacher. `root` supplies a seed and observation
    /// once per distinct learning row, oldest first. History is available
    /// to the learner without running extra searches. Each teacher input
    /// is an independent root, so include any required context in it.
    ///
    /// # Errors
    ///
    /// A failed teacher batch skips `root` for later batches.
    /// Teacher and learner errors preserve the sampling stream and pending
    /// count. State changes inside either callback belong to its caller.
    pub fn update_reanalyzed_sequences<S: Clone, P: BatchPolicy<S>, R, E>(
        &mut self,
        history: usize,
        length: NonZeroUsize,
        teacher: &mut P,
        root: impl Fn(&Transition<O, A, U, I>) -> (u64, &S),
        mut train: impl FnMut(
            &[&Sequence<'_, Transition<O, A, U, I>>],
            SequenceLabels<Decision<P::Action, P::Info>>,
        ) -> Result<R, E>,
    ) -> Result<Option<R>, ReanalysisError<P::Error, E>> {
        let limit = self.reanalysis_limit();
        self.update_sequences(
            &mut |batch: &[&Sequence<'_, Transition<O, A, U, I>>]| {
                let labels = refresh(teacher, batch.iter().copied(), &root, limit)
                    .map_err(ReanalysisError::Teacher)?;
                train(batch, labels).map_err(ReanalysisError::Learner)
            },
            history,
            length,
        )
    }
}

impl<O, A, U, I> PrioritizedTrainer<Transition<O, A, U, I>> {
    /// Refresh overlapping steps as in [`ReplayTrainer::update_reanalyzed_sequences`].
    /// Each draw keeps its own probability and replacement priority even
    /// when other draws use the same teacher decisions. See [`Self::update_sequences`].
    ///
    /// # Errors
    ///
    /// Both stages must succeed to commit the new priorities, random
    /// stream and update count.
    pub fn update_reanalyzed_sequences<S: Clone, P: BatchPolicy<S>, R, E>(
        &mut self,
        history: usize,
        length: NonZeroUsize,
        teacher: &mut P,
        root: impl Fn(&Transition<O, A, U, I>) -> (u64, &S),
        train: impl FnOnce(
            &[PrioritySample<'_, Sequence<'_, Transition<O, A, U, I>>>],
            SequenceLabels<Decision<P::Action, P::Info>>,
            &mut [NonZeroU64],
        ) -> Result<R, E>,
    ) -> Result<Option<R>, ReanalysisError<P::Error, E>> {
        let limit = self.reanalysis_limit();
        self.update_sequences(history, length, |batch, priorities| {
            let labels = refresh(teacher, batch.iter().map(|s| s.row), root, limit)
                .map_err(ReanalysisError::Teacher)?;
            train(batch, labels, priorities).map_err(ReanalysisError::Learner)
        })
    }
}
