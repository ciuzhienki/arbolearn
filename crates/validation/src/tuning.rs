//! Search for training interventions and check the winner on fresh starts.
//!
//! Each action is a complete way to continue from a common checkpoint. For
//! example, use [`Updates`] to vary minibatches or compare models of different
//! capacities. Use [`Tuner::run_on`] to score supervised validation rows
//! or [`Tuner::run`] for episodes. Build each candidate once, then freeze it. A sampled MCTS
//! root eliminates candidates on shared scenarios. Only the winning candidate
//! challenges the original checkpoint. Screening scores never enter that test.
//!
//! Keep final performance evaluation separate. The gate protects a comparison
//! between two frozen policies, conditional on their training data. It cannot
//! certify a future retraining run. See `docs/design/tuning.md`.

use crate::{Contest, PairedGate, Stop};
use arbolearn::{
    rl::EpisodeStart,
    rng::Rng,
    sampled::{self, Finalists, HalvingBudget, HalvingRoot},
};
use std::{fmt, num::NonZeroUsize};

mod updates;
pub use updates::Updates;

/// Independent search and confirmation budgets. Reuse one tuner across
/// rounds for a single task. Only accepted checkpoints replace the incumbent.
pub struct Tuner {
    gate: PairedGate,
    screening: u32,
    pairs: NonZeroUsize,
    round: u32,
    stream: Rng,
}

/// Candidate indices follow the caller's order. The confirmation compares
/// controllers 0 (incumbent) and 1 (winner). A decline, inconclusive result
/// or insufficient budget leaves `promoted` empty.
#[derive(Debug)]
pub struct Trial<T> {
    pub winner: usize,
    pub screening: Finalists<usize>,
    pub confirmation: Contest,
    pub promoted: Option<T>,
}

#[derive(Debug)]
pub enum Error<E> {
    /// No valid ranking is possible with the given candidates and budget.
    Schedule(sampled::Error),
    Training {
        index: usize,
        error: E,
    },
    /// Errors here use the index in the original list.
    Screening(crate::Error<E>),
    /// Errors here use 0 for the incumbent or 1 for the winning model.
    Confirmation(crate::Error<E>),
    /// Round counter or numerical risk budget exhausted.
    Exhausted,
}

impl<E> From<sampled::Error> for Error<E> {
    fn from(error: sampled::Error) -> Self {
        Self::Schedule(error)
    }
}

impl<E: fmt::Debug> fmt::Display for Error<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(e) => write!(f, "invalid training search ({e})"),
            Self::Training { index, error } => {
                write!(f, "training action {index} failed ({error:?})")
            }
            Self::Screening(e) => write!(f, "screening failed ({e})"),
            Self::Confirmation(e) => write!(f, "confirmation failed ({e})"),
            Self::Exhausted => f.write_str("training search exhausted its risk budget"),
        }
    }
}

impl<E: fmt::Debug> std::error::Error for Error<E> {}

// Distinct seed domains for fitting, halving and confirmation. Leave
// space for the phase increments performed by HalvingRoot.
fn seed(stream: &mut Rng, role: u64) -> u64 {
    (stream.next_u64() & ((1 << 61) - 1)) | (role << 62)
}

impl Tuner {
    /// Spend exactly `screening` evaluation episodes per completed search.
    /// Confirmation costs at most `2 * pairs` further episodes and can stop
    /// early. Training and final tests are additional work.
    pub fn new(gate: PairedGate, screening: u32, pairs: NonZeroUsize, seed: u64) -> Self {
        Self {
            gate,
            screening,
            pairs,
            round: 0,
            stream: Rng::new(seed),
        }
    }

    /// Train each proposal from `incumbent` with the same random seed. Keep
    /// the returned models unchanged during both evaluation phases. Each
    /// candidate must own its optimizer, replay state and mutable model data.
    /// There is one live model per candidate during screening. Unsuccessful
    /// candidates can be compact snapshots or handles to external storage.
    ///
    /// Round `k` (starting at 1) spends `risk / (k * (k + 1))`, even when a
    /// callback fails. These risks sum to the original gate risk. The bound
    /// requires fresh independent confirmation scenarios conditional on the
    /// entire history and the same assumptions as [`PairedGate::select`].
    /// The supplied generator separates random streams but cannot enforce
    /// independence if a callback reuses data or leaks evaluation outcomes.
    ///
    /// # Errors
    ///
    /// An empty list or insufficient coverage fails before training. Any
    /// invalid reward or failed callback terminates this round. Nothing is
    /// committed to the incumbent by the tuner.
    pub fn run<A, T, E>(
        &mut self,
        incumbent: &T,
        actions: &[A],
        train: impl FnMut(&T, &A, u64) -> Result<T, E>,
        mut score: impl FnMut(&T, &EpisodeStart) -> Result<f64, E>,
    ) -> Result<Trial<T>, Error<E>> {
        self.run_with(
            incumbent,
            actions,
            train,
            |model, start| score(model, &start),
            |seed, _| EpisodeStart::sequence(seed),
            EpisodeStart::sequence,
        )
    }

    /// Screen on a shared validation order, then compare the winner with the
    /// incumbent on fresh paired rows. Each candidate starts at the first
    /// screening row. Short screening slices cycle and carry no evidence.
    ///
    /// Keep training, screening, confirmation and final test groups disjoint.
    /// Score one independent unit per confirmation row in a prespecified order.
    /// Keep related samples together with [`crate::grouped_folds`]. The cursor
    /// prevents position reuse but cannot identify duplicated observations.
    /// Every attempted round consumes a full block of `pairs` rows, including
    /// failed callbacks and early stops. Reuse this tuner and the remaining
    /// slice when retrying. Never expose the confirmation rows to training.
    ///
    /// # Errors
    ///
    /// As for [`Self::run`]. Rejects empty screening data or a short confirmation
    /// block before training, without spending rows or a round.
    pub fn run_on<A, T, R, E>(
        &mut self,
        incumbent: &T,
        actions: &[A],
        screening: &[R],
        confirmation: &mut &[R],
        train: impl FnMut(&T, &A, u64) -> Result<T, E>,
        score: impl FnMut(&T, &R) -> Result<f64, E>,
    ) -> Result<Trial<T>, Error<E>> {
        let available = *confirmation;
        let Some((fresh, rest)) = available.split_at_checked(self.pairs.get()) else {
            return Err(Error::Schedule(sampled::Error::InvalidConfig));
        };
        if screening.is_empty() {
            return Err(Error::Schedule(sampled::Error::InvalidConfig));
        }
        let before = self.round;
        // Retire the block before any callback can inspect it, even on unwind.
        *confirmation = rest;
        let trial = self.run_with(
            incumbent,
            actions,
            train,
            score,
            |_, first| {
                screening
                    .iter()
                    .cycle()
                    .skip(first as usize % screening.len())
            },
            |_| fresh.iter(),
        );
        if self.round == before {
            *confirmation = available;
        }
        trial
    }

    fn run_with<A, T, E, R: Clone, S: Iterator<Item = R>, C: Iterator<Item = R>>(
        &mut self,
        incumbent: &T,
        actions: &[A],
        mut train: impl FnMut(&T, &A, u64) -> Result<T, E>,
        mut score: impl FnMut(&T, R) -> Result<f64, E>,
        screen_rows: impl Fn(u64, u32) -> S,
        confirm_rows: impl Fn(u64) -> C,
    ) -> Result<Trial<T>, Error<E>> {
        if actions.is_empty() || actions.len() > self.screening as usize {
            return Err(Error::Schedule(sampled::Error::InvalidConfig));
        }
        let round = self.round.checked_add(1).ok_or(Error::Exhausted)?;
        let k = f64::from(round);
        let mut gate = self.gate;
        gate.risk /= k * (k + 1.);
        if gate.risk == 0. {
            return Err(Error::Exhausted);
        }
        let mut stream = self.stream.clone();
        let fit = seed(&mut stream, 0);
        let mut root = HalvingRoot::new(
            (0..actions.len()).collect(),
            seed(&mut stream, 1),
            HalvingBudget {
                episodes: self.screening,
                initial_rounds: 1,
                finalists: 1,
            },
        )?;
        let confirm = seed(&mut stream, 2);
        self.stream = stream;
        self.round = round;
        let mut models = actions
            .iter()
            .enumerate()
            .map(|(index, a)| {
                train(incumbent, a, fit).map_err(|error| Error::Training { index, error })
            })
            .collect::<Result<Vec<_>, _>>()?;
        while let Some(request) = root.next_request() {
            let index = request.slot;
            let model = models
                .get(index)
                .ok_or(Error::Schedule(sampled::Error::NoRequest))?;
            let rewards = screen_rows(request.seed, request.first)
                .take(request.episodes)
                .enumerate()
                .map(|(offset, start)| {
                    let value = score(model, start).map_err(|error| {
                        Error::Screening(crate::Error::Evaluation { index, error })
                    })?;
                    if !(gate.low..=gate.high).contains(&value) {
                        return Err(Error::Screening(crate::Error::OutOfRange {
                            index,
                            episode: request.first as usize + offset,
                        }));
                    }
                    Ok(value)
                });
            root.try_submit(request, rewards)?;
        }
        let screening = root
            .finish()
            .ok_or(Error::Schedule(sampled::Error::NoRequest))?;
        let winner = screening.best_paired_slot()?;
        let chosen = models.swap_remove(winner);
        drop(models);
        let race = gate
            .compare(
                [incumbent, &chosen],
                || confirm_rows(confirm),
                self.pairs,
                |model, start| score(*model, start),
            )
            .map_err(Error::Confirmation)?;
        let confirmation = race
            .contests
            .into_iter()
            .next()
            .ok_or(Error::Confirmation(crate::Error::Empty))?;
        let promoted = (confirmation.stop == Stop::Promote).then_some(chosen);
        Ok(Trial {
            winner,
            screening,
            confirmation,
            promoted,
        })
    }
}
