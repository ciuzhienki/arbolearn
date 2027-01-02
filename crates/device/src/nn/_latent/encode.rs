//! Encode variable length histories on the same CPU scheduler used by tree search.

use super::Latent;
use crate::workers::Workers;
use arbolearn::rl::latent::{Error, Frame, State, Weights};
use std::num::NonZeroUsize;

/// Observations from reset to the current decision. Each step records the action
/// actually played, its reward, and the features of the following observation.
#[derive(Debug)]
pub struct History<'a, F> {
    pub initial: &'a [f32],
    pub steps: &'a [(usize, f64, F)],
}

impl Latent {
    /// Encode independent real histories before [`crate::Recurrent::from_latent`].
    /// The output order is the input order. At most `workers` CPU threads run,
    /// with bounded temporary storage per worker even for long histories.
    ///
    /// # Errors
    ///
    /// Checks every observation, slot, and reward as in [`Weights::encode`].
    pub fn encode_histories<F: AsRef<[f32]> + Sync>(
        weights: &Weights,
        rows: &[History<'_, F>],
        workers: NonZeroUsize,
    ) -> Result<Vec<State>, Error> {
        Self::map(rows, workers, |part| block(weights, part))
    }

    /// Update one real frame per lane on the search scheduler. A reset and a
    /// normal update may appear in the same batch.
    ///
    /// # Errors
    ///
    /// As in [`Weights::encode_batch`]. Failed batches leave all inputs intact.
    pub fn encode_frames(
        weights: &Weights,
        frames: &[Frame<'_>],
        workers: NonZeroUsize,
    ) -> Result<Vec<State>, Error> {
        Self::map(frames, workers, |part| weights.encode_batch(part))
    }

    fn map<T: Sync>(
        rows: &[T],
        workers: NonZeroUsize,
        run: impl Fn(&[T]) -> Result<Vec<State>, Error> + Sync,
    ) -> Result<Vec<State>, Error> {
        const BLOCK: usize = 32;
        if rows.len() <= BLOCK {
            return run(rows);
        }
        let count = rows.len().div_ceil(BLOCK);
        let pool = Workers::new(workers.get().min(count));
        let mut chunks = vec![Ok(Vec::new()); count];
        pool.each(rows.chunks(BLOCK).zip(&mut chunks), |(rows, out)| {
            *out = run(rows);
        });
        let mut states = Vec::with_capacity(rows.len());
        for chunk in chunks {
            states.extend(chunk?);
        }
        Ok(states)
    }
}

fn block<F: AsRef<[f32]>>(weights: &Weights, rows: &[History<'_, F>]) -> Result<Vec<State>, Error> {
    let mut states = rows
        .iter()
        .map(|row| weights.encode(row.initial, None))
        .collect::<Result<Vec<_>, _>>()?;
    let steps = rows.iter().map(|r| r.steps.len()).max().unwrap_or_default();
    for step in 0..steps {
        let frames = rows
            .iter()
            .zip(&states)
            .filter_map(|(row, state)| {
                let (action, reward, features) = row.steps.get(step)?;
                Some(Frame {
                    features: features.as_ref(),
                    previous: Some((state, *action, *reward)),
                })
            })
            .collect::<Vec<_>>();
        let next = weights.encode_batch(&frames)?;
        if next.len() == states.len() {
            states = next;
        } else {
            let active = rows
                .iter()
                .zip(&mut states)
                .filter_map(|(row, state)| (step < row.steps.len()).then_some(state));
            for (state, update) in active.zip(next) {
                *state = update;
            }
        }
    }
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::latent::Shape;

    #[test]
    fn uneven_histories_match_independent_encoder_states() {
        let shape = Shape::gated(2, 35, 2).unwrap();
        let weights = Weights::new(
            shape,
            (0..shape.parameters())
                .map(|i| (i as f32 % 29. - 14.) / 79.)
                .collect(),
        )
        .unwrap();
        let steps: Vec<_> = (0..71)
            .map(|i| {
                (0..(i * 11) % 8)
                    .map(|t| (t % 2, i as f64 * 0.0007, [i as f32 * 0.125, t as f32]))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut rows: Vec<_> = steps
            .iter()
            .map(|steps| History {
                initial: &[0.5, -2.5],
                steps,
            })
            .collect();
        let expected = rows
            .iter()
            .map(|row| {
                let mut state = weights.encode(row.initial, None).unwrap();
                for (a, r, x) in row.steps {
                    state = weights.encode(x, Some((&state, *a, *r))).unwrap();
                }
                state
            })
            .collect::<Vec<_>>();
        for count in [1, 2, 3, 1000] {
            let count = NonZeroUsize::new(count).unwrap();
            assert_eq!(
                Latent::encode_histories(&weights, &rows, count),
                Ok(expected.clone())
            );
            assert_eq!(
                Latent::encode_histories(&weights, &rows[..0], count),
                Ok(vec![])
            );
        }
        rows[49].initial = &[f32::NAN, 0.];
        rows[68].initial = &[];
        assert_eq!(
            Latent::encode_histories(&weights, &rows, NonZeroUsize::new(3).unwrap()),
            Err(Error::NonFinite)
        );
    }
}
