//! Encode independent observations in order, sharing each row of the encoder.

use super::{Error, Player, Shape, State, Utility, Weights, accumulate};

/// One observation at reset (`None`) or after a real action (`state, action, reward`).
/// The previous state must belong to the same snapshot.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a, U = f64> {
    pub features: &'a [f32],
    pub previous: Option<(&'a State<U>, usize, U)>,
}

impl<'a, U: Utility> Frame<'a, U> {
    pub(super) fn validate(self, weights: &Weights<U>) -> Result<(), Error> {
        if self.previous.is_some_and(|(h, _, _)| !weights.owns(h)) {
            return Err(Error::Snapshot);
        }
        if self.features.len() != weights.shape.features {
            return Err(Error::Dimensions);
        }
        if self
            .previous
            .is_some_and(|(_, a, _)| a >= weights.shape.actions)
        {
            return Err(Error::Action);
        }
        if (0..U::PLAYERS).any(|p| !self.reward(p).is_finite())
            || self.features.iter().any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    fn reward(self, player: u8) -> f32 {
        self.previous.map_or(0., |(_, _, r)| r.of(player) as f32)
    }

    pub(super) fn hidden(self) -> &'a [f32] {
        self.previous.map_or(&[], |(s, _, _)| s.hidden())
    }

    pub(super) fn tail(self, shape: Shape<U>, player: Player) -> impl Iterator<Item = f32> + 'a
    where
        U: 'a,
    {
        let actions = shape.actions();
        let previous_action = self.previous.map(|(_, action, _)| action);
        self.features
            .iter()
            .copied()
            .chain((0..actions).map(move |a| f32::from(Some(a) == previous_action)))
            .chain((0..U::PLAYERS).map(move |p| self.reward(p)))
            .chain((0..shape.heads().actor.len()).map(move |p| f32::from(p == usize::from(player))))
    }
}

const ROWS: usize = 4;

impl Weights {
    /// Encode independent observations. Equivalent to calling [`Self::encode`]
    /// on each frame in order. Initial observations and updates may share a batch.
    /// No dependency on a tensor runtime or a thread pool.
    ///
    /// # Errors
    ///
    /// Rejects invalid frames and numerical overflow, returning no partial results.
    pub fn encode_batch(&self, frames: &[Frame<'_>]) -> Result<Vec<State>, Error> {
        self.encode_rows(frames, |f| (0, f))
    }
}

impl<U: Utility> Weights<U> {
    /// Batch the same computation as [`Self::encode_turn`]. Actors and
    /// policy slots use independent coordinate systems. Supply one
    /// `(player, frame)` pair per observation, in output order.
    ///
    /// # Errors
    ///
    /// Rejects an unknown actor or invalid frame before returning any states.
    pub fn encode_turns(&self, turns: &[(Player, Frame<'_, U>)]) -> Result<Vec<State<U>>, Error> {
        self.encode_rows(turns, |x| x)
    }

    fn encode_rows<'a, T: Copy>(
        &self,
        rows: &[T],
        decode: impl Fn(T) -> (Player, Frame<'a, U>),
    ) -> Result<Vec<State<U>>, Error>
    where
        U: 'a,
    {
        let mut states = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(ROWS) {
            if self.shape.hidden >= 32
                && let Some(group) = chunk.first_chunk::<ROWS>().map(|items| items.map(&decode))
                && group.iter().all(|(_, frame)| frame.previous.is_some())
            {
                self.encode_group(group, &mut states)?;
            } else {
                for &item in chunk {
                    let (player, frame) = decode(item);
                    states.push(self.encode_turn(
                        super::Turn {
                            player,
                            features: frame.features,
                        },
                        frame.previous,
                    )?);
                }
            }
        }
        Ok(states)
    }

    fn encode_group(
        &self,
        frames: [(Player, Frame<'_, U>); ROWS],
        states: &mut Vec<State<U>>,
    ) -> Result<(), Error> {
        for (player, frame) in frames {
            if player >= U::PLAYERS {
                return Err(Error::Dimensions);
            }
            frame.validate(self)?;
        }
        let [(inputs, width), (j, h), (_, out)] = self.shape.layers();
        let (encoder, rest) = self.data.split_at((inputs + 1) * width);
        let head = rest.split_at((j + 1) * h).1;
        let (projection, tail) = encoder.split_at(h * width);
        let (tail, bias) = tail.split_at(tail.len() - width);
        let mut data: [Vec<f32>; ROWS] = std::array::from_fn(|_| {
            let mut row = Vec::with_capacity(width.max(h + out));
            row.extend_from_slice(bias);
            row
        });
        let hidden = frames.map(|(_, f)| f.hidden());
        // Each dot product sees the same additions in the same order as affine.
        for (i, row) in projection.chunks_exact(width).enumerate() {
            for (src, dst) in hidden.iter().zip(&mut data) {
                let x = *src.get(i).ok_or(Error::Dimensions)?;
                if x != 0. {
                    for (y, &w) in dst.iter_mut().zip(row) {
                        *y += x * w;
                    }
                }
            }
        }
        for ((player, frame), mut row) in frames.into_iter().zip(data) {
            accumulate(tail, frame.tail(self.shape, player), &mut row)?;
            row.resize(width.max(h + out), 0.);
            let mut state = self.finish(row, Some(frame.hidden()), width, head)?;
            state.observed_player = (U::PLAYERS > 1).then_some(player);
            states.push(state);
        }
        Ok(())
    }
}
