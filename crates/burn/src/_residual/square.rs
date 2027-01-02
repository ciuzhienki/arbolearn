//! Tied coefficients for the eight rotations and reflections of a square.
//!
//! Each group of hidden planes uses the regular representation. Applying
//! a view moves the pixels and left-multiplies the hidden orientations.
//! A convolution intertwines these two actions when transforming the
//! output plane, input plane and displacement preserves its coefficient.
//! In the readout we transform the hidden feature and the action together.
//! Every orbit contains a hidden orientation, so its length is always eight.

pub(crate) use super::grid::VIEWS;
use super::grid::View;
use super::{Error, ResidualConfig};

impl View {
    fn compose(self, inner: usize) -> usize {
        // A transpose exchanges the axes of the preceding reflections.
        let before = if self.0 & 1 == 0 {
            inner
        } else {
            (inner & 1) | ((inner & 2) << 1) | ((inner & 4) >> 1)
        };
        self.0 ^ before
    }

    fn plane(self, i: usize, group: usize) -> usize {
        self.compose(i / group) * group + i % group
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Order {
    /// Standard flat parameters. Separate policy and value matrices.
    Flat,
    /// Channel planes and interleaved policy and value outputs.
    #[cfg(feature = "cuda-fast")]
    Planes,
    /// Adjacent channels and interleaved outputs.
    #[cfg(feature = "cuda-fast")]
    Adjacent,
}

/// Offsets in column-major order, one column per view. The first
/// column selects the initial coefficients for the independent weights.
pub(crate) struct Orbits(Vec<u32>);

impl Orbits {
    fn new(len: usize, offset: impl Fn(View, usize) -> usize) -> Result<Self, Error> {
        // The device kernel has one writer per orbit. Validate the entire
        // permutation here so its reads and writes are disjoint and in bounds.
        if len == 0 || !len.is_multiple_of(VIEWS) || len > i32::MAX as usize {
            return Err(Error::Dimensions);
        }
        let mut seen = Vec::new();
        seen.try_reserve_exact(len).map_err(|_| Error::Dimensions)?;
        seen.resize(len, false);
        let mut table = Vec::new();
        table
            .try_reserve_exact(len)
            .map_err(|_| Error::Dimensions)?;
        for view in 0..VIEWS {
            for i in 0..len / VIEWS {
                let index = offset(View(view), i);
                let used = seen.get_mut(index).ok_or(Error::Dimensions)?;
                if std::mem::replace(used, true) {
                    return Err(Error::Dimensions);
                }
                table.push(index as u32);
            }
        }
        Ok(Self(table))
    }

    #[cfg(feature = "cuda-fast")]
    pub(crate) fn offsets(&self) -> &[u32] {
        &self.0
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    #[allow(clippy::indexing_slicing)] // Orbits::new checks all columns and offsets.
    pub(crate) fn groups(&self) -> impl Iterator<Item = [usize; VIEWS]> + '_ {
        let count = self.len() / VIEWS;
        (0..count).map(move |i| std::array::from_fn(|v| self.0[i + v * count] as usize))
    }
}

pub(crate) struct Tables<T> {
    pub(crate) stem: T,
    // The two convolutions of every residual block use the same permutation.
    pub(crate) hidden: Option<T>,
    pub(crate) heads: T,
}

impl<T> Tables<T> {
    #[cfg(feature = "cuda-fast")]
    pub(crate) fn filter(&self, i: usize) -> Result<&T, Error> {
        if i == 0 {
            Ok(&self.stem)
        } else {
            self.hidden.as_ref().ok_or(Error::Dimensions)
        }
    }
}

impl Tables<Orbits> {
    pub(crate) fn groups(&self, blocks: usize) -> impl Iterator<Item = [usize; VIEWS]> + '_ {
        let mut base = 0;
        std::iter::once(&self.stem)
            .chain(
                self.hidden
                    .iter()
                    .flat_map(move |t| std::iter::repeat_n(t, blocks * 2)),
            )
            .chain(std::iter::once(&self.heads))
            .flat_map(move |t| {
                let offset = base;
                base += t.len();
                t.groups().map(move |group| group.map(|i| i + offset))
            })
    }

    #[allow(clippy::indexing_slicing)] // Same checked shape for the weights and tables.
    pub(crate) fn initialize(&self, weights: &mut [f32], blocks: usize) {
        for group in self.groups(blocks) {
            let value = weights[group[0]];
            for i in group {
                weights[i] = value;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Square(ResidualConfig);

impl Square {
    pub(crate) fn new(c: ResidualConfig) -> Result<Self, Error> {
        c.parameters()?;
        let [side, width, _] = c.image;
        if side != width || !c.width.is_multiple_of(VIEWS) || c.actions < side * side {
            return Err(Error::Dimensions);
        }
        Ok(Self(c))
    }

    pub(crate) fn flat(self) -> Result<Tables<Orbits>, Error> {
        self.tables(Order::Flat, Ok)
    }

    pub(crate) fn tables<T>(
        self,
        order: Order,
        mut map: impl FnMut(Orbits) -> Result<T, Error>,
    ) -> Result<Tables<T>, Error> {
        let c = self.0;
        let side = c.image[0];
        let pixels = side * side;
        let group = c.width / VIEWS;
        let outputs = c.actions + c.values;
        let filter = |stem: bool| {
            let channels = if stem { c.image[2] } else { c.width };
            Orbits::new(c.width * channels * 9, |g, i| {
                let out = g.plane(i / (channels * 9), group);
                let input = i / 9 % channels;
                let input = if stem { input } else { g.plane(input, group) };
                let pos = g.cell(i % 9, 3);
                match order {
                    #[cfg(feature = "cuda-fast")]
                    Order::Adjacent => (out * 9 + pos) * channels + input,
                    _ => (out * channels + input) * 9 + pos,
                }
            })
        };
        let stem = map(filter(true)?)?;
        let hidden = if c.blocks == 0 {
            None
        } else {
            Some(map(filter(false)?)?)
        };
        let heads = map(Orbits::new(c.width * pixels * outputs, |g, i| {
            let pos = g.cell(i / outputs / group, side);
            let channel = g.plane(i / outputs % group, group);
            let slot = g.cell(i % outputs, side);
            let row = pos * c.width + channel;
            match order {
                Order::Flat if slot < c.actions => row * c.actions + slot,
                Order::Flat => pixels * c.width * c.actions + row * c.values + slot - c.actions,
                #[cfg(feature = "cuda-fast")]
                Order::Adjacent => row * outputs + slot,
                #[cfg(feature = "cuda-fast")]
                Order::Planes => (channel * pixels + pos) * outputs + slot,
            }
        })?)?;
        Ok(Tables {
            stem,
            hidden,
            heads,
        })
    }
}

impl ResidualConfig {
    /// Initialize a square-equivariant network in ordinary flat weight order.
    ///
    /// Input channels are scalar fields. The first `side²` policy slots are
    /// row-major cells. All other logits and every value are invariant. The
    /// hidden planes form eight equal orientation groups. Copy the identity
    /// orientation of each output filter and each head input to its orbit.
    /// This preserves the scale of random initialization and is idempotent.
    /// It can discard information from an independently trained network.
    ///
    /// Use [`crate::planning::Distillation::tie_square`] to preserve this
    /// constraint through updates. Ordinary inference needs no extra passes.
    ///
    /// # Errors
    ///
    /// Rejects invalid or non-square grids, hidden widths not divisible by
    /// eight, too few action slots, invalid weights or unavailable storage.
    pub fn tie_square(self, weights: &mut [f32]) -> Result<(), Error> {
        self.check(weights)?;
        Square::new(self)?.flat()?.initialize(weights, self.blocks);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests;
