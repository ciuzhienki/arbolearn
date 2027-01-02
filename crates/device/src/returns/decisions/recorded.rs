//! Convert typed trajectories to dense search indices and payoff columns.

use super::{DecisionBatch, Error, VTraceSteps, dimensions};
use crate::returns::Slots;
use arbolearn::{
    rl::{End, Transition},
    utility::Utility,
};

/// Owned time-major columns for [`VTraceSteps`]. The mapping from observations and actions to search rows and slots is up to the caller. This keeps observations and policy metadata out of the numeric batch.
///
/// ```
/// use arbolearn::rl::{Step, Transition};
/// use arbolearn_device::{DecisionSteps, VectorTargets};
///
/// let rows = [
///     Transition { observation: 0, action: 0, info: 0.5, next: Step::new(1, 1.) },
///     Transition { observation: 1, action: 1, info: 1., next: Step::terminal(2, 8.) },
/// ];
/// let path = DecisionSteps::from_transitions(
///     &rows, 1, |_, row| (row.observation, row.action, row.info), |_, _| None,
/// )?;
/// let labels = VectorTargets {
///     actions: 2, players: 1, policy: vec![0.5; 4], value: vec![3., 2.],
/// };
/// assert_eq!(labels.decisions()?.returns(path.as_steps(), 0.5, 1., 1)?, [3.5, 5.]);
/// # Ok::<(),arbolearn_device::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct DecisionSteps {
    lanes: usize,
    players: usize,
    rewards: Vec<f64>,
    discounts: Vec<f64>,
    // A recording is nonempty. An empty index column represents the
    // identity mapping without allocating a second time-major buffer.
    roots: Vec<u32>,
    actions: Vec<u32>,
    behavior: Vec<f64>,
    cuts: Option<Vec<bool>>,
    bootstrap: Option<Vec<f64>>,
    bootstrap_roots: Option<Vec<u32>>,
    slots: Option<Slots>,
}

impl Slots {
    fn new(path: VTraceSteps<'_>, rows: usize, width: usize, players: usize) -> Option<Self> {
        if !matches!(players, 1 | 2)
            || path.actions.len() < 1024
            || path.lanes < 8
            || path.bootstrap_roots.is_some()
            || rows.checked_mul(width)? > i32::MAX as usize
        {
            return None;
        }
        let mut offsets = Vec::with_capacity(path.actions.len());
        let mut valid = true;
        for (i, &action) in path.actions.iter().enumerate() {
            let id = match path.roots {
                Some(ids) => *ids.get(i)? as usize,
                None => i,
            };
            if id >= rows || action as usize >= width {
                // Preserve the usual ordered diagnostic at lookup time.
                return None;
            }
            let d = *path.discounts.get(i)?;
            let mu = *path.behavior.get(i)?;
            valid &= path
                .rewards
                .get(i * players..(i + 1) * players)?
                .iter()
                .all(|x| x.is_finite())
                & (0. ..=1.).contains(&d)
                & (mu > 0.)
                & (mu <= 1.);
            offsets.push((id * width + action as usize) as u32);
        }
        valid.then_some(Self {
            rows,
            width,
            offsets,
        })
    }
}

impl DecisionSteps {
    fn offsets(&self, batch: &DecisionBatch<impl AsRef<[f64]>>) -> Option<&[u32]> {
        self.slots.as_ref()?.for_batch(batch, self.players)
    }

    /// Re-evaluate the recorded decisions under a fresh search policy.
    /// Reuses checked slot offsets when the table layout is unchanged.
    ///
    /// # Errors
    ///
    /// As for [`DecisionBatch::returns`] on [`Self::as_steps`].
    pub fn returns(
        &self,
        batch: &DecisionBatch<impl AsRef<[f64]>>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        batch.scan::<false>(self.as_steps(), gamma, lambda, workers, self.offsets(batch))
    }

    /// As [`Self::returns`], in advantage coordinates.
    ///
    /// # Errors
    ///
    /// As for [`DecisionBatch::advantage_returns`].
    pub fn advantage_returns(
        &self,
        batch: &DecisionBatch<impl AsRef<[f64]>>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        batch.scan::<true>(self.as_steps(), gamma, lambda, workers, self.offsets(batch))
    }

    /// Pack transitions from successive environment steps. Keep each lane in the same position for the entire window. The first callback receives the flat row index and returns `(decision row, action slot, behavior probability)`.
    ///
    /// On a live truncation or a live final step in a lane, `bootstrap` receives the row index and the actual observation before reset. Supply its payoff in fixed player order. A missing payoff is allowed when its effective coefficient is zero. The lookup checks this under each target policy. If a new policy changes a boundary prediction, update the bootstrap before using that policy.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, non-finite rewards, invalid task discounts or collection probabilities, and indices that do not fit in 32 bits. Lookup checks the indices against the chosen search table.
    pub fn from_transitions<O, A, R: Utility, I>(
        rows: &[Transition<O, A, R, I>],
        lanes: usize,
        index: impl FnMut(usize, &Transition<O, A, R, I>) -> (usize, usize, f64),
        mut bootstrap: impl FnMut(usize, &O) -> Option<R>,
    ) -> Result<Self, Error> {
        Self::pack(rows, lanes, index, |path, row, obs| {
            if let Some(value) = bootstrap(row, obs) {
                let players = path.players;
                let n = rows.len() * players;
                let column = path.bootstrap.get_or_insert_with(|| vec![f64::NAN; n]);
                let dst = column
                    .get_mut(row * players..(row + 1) * players)
                    .ok_or(Error::Dimensions)?;
                for (cell, p) in dst.iter_mut().zip(0..R::PLAYERS) {
                    *cell = value.of(p);
                }
            }
            Ok(())
        })
    }

    /// As [`Self::from_transitions`], but save the search row of each live final observation. Its baseline is read from the current policy snapshot on every lookup. Keep the row order stable across snapshots.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_transitions`]. A missing final row is valid only for an inactive branch. Lookup reports the entering transition for an invalid live index.
    pub fn from_indexed_transitions<O, A, R: Utility, I>(
        rows: &[Transition<O, A, R, I>],
        lanes: usize,
        index: impl FnMut(usize, &Transition<O, A, R, I>) -> (usize, usize, f64),
        mut final_row: impl FnMut(usize, &O) -> Option<usize>,
    ) -> Result<Self, Error> {
        Self::pack(rows, lanes, index, |path, row, obs| {
            if let Some(id) = final_row(row, obs) {
                let ids = path
                    .bootstrap_roots
                    .get_or_insert_with(|| vec![u32::MAX; rows.len()]);
                *ids.get_mut(row).ok_or(Error::Dimensions)? =
                    u32::try_from(id).map_err(|_| Error::Transition { row })?;
            }
            Ok(())
        })
    }

    fn pack<O, A, R: Utility, I>(
        rows: &[Transition<O, A, R, I>],
        lanes: usize,
        mut index: impl FnMut(usize, &Transition<O, A, R, I>) -> (usize, usize, f64),
        mut boundary: impl FnMut(&mut Self, usize, &O) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let count = rows.len();
        dimensions(count, lanes)?;
        let players = usize::from(R::PLAYERS);
        let n = count.checked_mul(players).ok_or(Error::Dimensions)?;
        dimensions(n, lanes * players)?;
        let mut result = Self {
            lanes,
            players,
            rewards: Vec::with_capacity(n),
            discounts: Vec::with_capacity(count),
            roots: Vec::with_capacity(count),
            actions: Vec::with_capacity(count),
            behavior: Vec::with_capacity(count),
            cuts: None,
            bootstrap: None,
            bootstrap_roots: None,
            slots: None,
        };
        for (row, transition) in rows.iter().enumerate() {
            let step = &transition.next;
            let (id, action, mu) = index(row, transition);
            let invalid = Error::Transition { row };
            if !(mu > 0. && mu <= 1. && (0. ..=1.).contains(&step.discount)) {
                return Err(invalid);
            }
            let edge = step.backup(1.);
            for player in 0..R::PLAYERS {
                let r = edge.reward.of(player);
                if !r.is_finite() {
                    return Err(invalid);
                }
                result.rewards.push(r);
            }
            result
                .roots
                .push(u32::try_from(id).map_err(|_| invalid.clone())?);
            result
                .actions
                .push(u32::try_from(action).map_err(|_| invalid.clone())?);
            result.behavior.push(mu);
            result.discounts.push(edge.discount);
            if edge.discount == 0. {
                continue;
            }
            if row < count - lanes {
                if step.end != End::Truncated {
                    continue;
                }
                let cuts = result.cuts.get_or_insert_with(|| vec![false; count]);
                *cuts.get_mut(row).ok_or(Error::Dimensions)? = true;
            }
            boundary(&mut result, row, &step.observation)?;
        }
        Ok(result)
    }

    /// Steps, physical lanes, and players.
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.actions.len() / self.lanes, self.lanes, self.players)
    }

    /// Borrow all columns without copying. Supply either `bootstrap` or `bootstrap_roots` for live boundaries.
    #[must_use]
    pub fn as_steps(&self) -> VTraceSteps<'_> {
        VTraceSteps {
            lanes: self.lanes,
            rewards: &self.rewards,
            discounts: &self.discounts,
            roots: (!self.roots.is_empty()).then_some(self.roots.as_slice()),
            actions: &self.actions,
            behavior: &self.behavior,
            cuts: self.cuts.as_deref(),
            bootstrap: self.bootstrap.as_deref(),
            bootstrap_roots: self.bootstrap_roots.as_deref(),
        }
    }
}

impl<C: AsRef<[f64]>> DecisionBatch<C> {
    /// Copy a recording once for repeated evaluation under new search policies.
    /// The result owns the time-major inputs, including cut flags and final
    /// observations. It retains neither the policy nor any predicted values
    /// from this decision batch. For large one- or two-player recordings, up to one
    /// extra 32-bit index per decision accelerates [`DecisionSteps::returns`].
    /// Omitting `roots` keeps the contiguous layout.
    ///
    /// # Errors
    ///
    /// Checks the column lengths and player count. As with a device recording,
    /// individual actions and live boundaries are checked at lookup time. A
    /// subsequent policy can change the support and the effective discounts.
    pub fn record(&self, steps: VTraceSteps<'_>) -> Result<DecisionSteps, Error> {
        let (rows, width, players) = self.shape();
        steps.check_layout(rows, players)?;
        Ok(DecisionSteps {
            slots: Slots::new(steps, rows, width, players),
            lanes: steps.lanes,
            players,
            rewards: steps.rewards.to_vec(),
            discounts: steps.discounts.to_vec(),
            roots: steps.roots.unwrap_or_default().to_vec(),
            actions: steps.actions.to_vec(),
            behavior: steps.behavior.to_vec(),
            cuts: steps.cuts.map(<[_]>::to_vec),
            bootstrap: steps.bootstrap.map(<[_]>::to_vec),
            bootstrap_roots: steps.bootstrap_roots.map(<[_]>::to_vec),
        })
    }
}
