//! Fold spatial priors into trained policy and value heads.

use super::{Error, ResidualConfig};

/// Adjust how strongly a feature discriminates among nearby and distant
/// actions. The first `rows * columns` actions must name the grid cells in
/// row-major order. Extra actions, for example pass, are left unchanged.
///
/// Apply this once when exporting a fitted model. Search still evaluates
/// the usual dense head and masks illegal actions before using the logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyLocality {
    radius: usize,
    near: f32,
    far: f32,
}

impl PolicyLocality {
    /// A feature is near a move if the two cells differ by at most `radius`
    /// in each coordinate. Zero restricts the near region to the cell itself.
    ///
    /// # Errors
    ///
    /// Rejects negative or non-finite gains.
    pub fn new(radius: usize, near: f32, far: f32) -> Result<Self, Error> {
        if ![near, far].into_iter().all(|x| x.is_finite() && x >= 0.) {
            return Err(Error::InvalidGain);
        }
        Ok(Self { radius, near, far })
    }

    /// Return a calibrated copy of a flat [model export](super::ResidualNet::export).
    /// For each feature separately, subtract the mean of its coefficients
    /// across cell actions, scale each deviation and add the mean back.
    /// Centering keeps a shared offset from becoming a spatial preference.
    /// Unit gains copy the parameters bit for bit. Value outputs and the
    /// convolutional representation are independent of both gains.
    ///
    /// # Errors
    ///
    /// Rejects missing cell actions, invalid dimensions, non-finite
    /// parameters and gains that overflow a coefficient.
    pub fn apply(self, config: ResidualConfig, weights: &[f32]) -> Result<Vec<f32>, Error> {
        config.check(weights)?;
        let [rows, columns, _] = config.image;
        let cells = rows * columns;
        if config.actions < cells {
            return Err(Error::Dimensions);
        }
        let mut out = weights.to_vec();
        if self.near == 1. && self.far == 1. {
            return Ok(out);
        }
        let features = cells * config.width;
        let end = weights.len() - features * config.values;
        let start = end - features * config.actions;
        let policy = out.get_mut(start..end).ok_or(Error::Dimensions)?;
        for (i, row) in policy.chunks_exact_mut(config.actions).enumerate() {
            let pixel = i / config.width;
            let (y, x) = (pixel / columns, pixel % columns);
            let (moves, _) = row.split_at_mut(cells);
            let center = moves.iter().map(|&w| f64::from(w)).sum::<f64>() / cells as f64;
            for (j, w) in moves.iter_mut().enumerate() {
                let near = y.abs_diff(j / columns) <= self.radius
                    && x.abs_diff(j % columns) <= self.radius;
                let gain = if near { self.near } else { self.far };
                if gain != 1. {
                    let previous = f64::from(*w);
                    let delta = previous - center;
                    *w = if gain <= 1. {
                        center + delta * f64::from(gain)
                    } else {
                        previous + delta * (f64::from(gain) - 1.)
                    } as f32;
                    if !w.is_finite() {
                        return Err(Error::Output);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Shrink each value coefficient toward the average across rotations
/// and reflections of its cell. Then scale the resulting value logits.
///
/// Use on the exported weights of a square grid when its value should
/// have little dependence on orientation. Each hidden channel and
/// output is treated separately. The transform does not require tied
/// convolution filters and cannot make an arbitrary network invariant.
/// It adds no work to the search itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueSymmetry {
    blend: f32,
    gain: f32,
}

impl ValueSymmetry {
    /// A blend of zero retains each coefficient, one replaces it with
    /// its orbit mean. The gain acts before the value activation.
    ///
    /// # Errors
    ///
    /// Rejects blends outside `[0, 1]` and non-finite or negative gains.
    pub fn new(blend: f32, gain: f32) -> Result<Self, Error> {
        if !(0. ..=1.).contains(&blend) || !gain.is_finite() || gain < 0. {
            return Err(Error::InvalidGain);
        }
        Ok(Self { blend, gain })
    }

    /// Return a copy of a flat [model export](super::ResidualNet::export)
    /// with the adjusted value head. Policy and convolution parameters
    /// are copied bit for bit.
    ///
    /// # Errors
    ///
    /// Rejects non-square grids, malformed or non-finite weights and
    /// gains that overflow a coefficient.
    pub fn apply(self, config: ResidualConfig, weights: &[f32]) -> Result<Vec<f32>, Error> {
        use super::grid::{VIEWS, View};

        config.check(weights)?;
        let [side, columns, _] = config.image;
        if side != columns {
            return Err(Error::Dimensions);
        }
        let mut out = weights.to_vec();
        if self.blend == 0. && self.gain == 1. {
            return Ok(out);
        }
        let stride = config.width * config.values;
        let offset = weights.len() - side * side * stride;
        let head = out.get_mut(offset..).ok_or(Error::Dimensions)?;
        let raw = weights.get(offset..).ok_or(Error::Dimensions)?;
        let blend = f64::from(self.blend);
        for cell in 0..side * side {
            let orbit: [_; VIEWS] = std::array::from_fn(|v| View(v).cell(cell, side));
            if orbit.iter().any(|&other| other < cell) {
                continue;
            }
            // Average in the same order for the whole orbit. Repeated
            // images of a diagonal or center have equal multiplicity.
            // Read from the immutable export even for a repeated cell.
            for feature in 0..stride {
                let read = |i: usize| raw.get(i * stride + feature).copied().map(f64::from);
                let mean = orbit
                    .iter()
                    .try_fold(0., |total, &i| Some(total + read(i)?))
                    .ok_or(Error::Dimensions)?
                    / VIEWS as f64;
                for i in orbit {
                    let w = head
                        .get_mut(i * stride + feature)
                        .ok_or(Error::Dimensions)?;
                    let x = read(i).ok_or(Error::Dimensions)? * (1. - blend) + mean * blend;
                    *w = (x * f64::from(self.gain)) as f32;
                    if !w.is_finite() {
                        return Err(Error::Output);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: ResidualConfig = ResidualConfig {
        image: [2, 3, 1],
        blocks: 0,
        width: 2,
        actions: 8,
        values: 2,
    };

    #[test]
    fn rectangular_locality_uses_the_feature_and_move_pixels() -> Result<(), Error> {
        let mut w = vec![-0.; GRID.parameters()?];
        let offset = 9 * GRID.width;
        let row = [0., 2., 4., 6., 8., 10., 101., -42.];
        for i in 0..12 {
            let start = offset + i * 8;
            w[start..start + 8].copy_from_slice(&row.map(|v| v + i as f32));
        }
        let apply = |r, a, b| PolicyLocality::new(r, a, b)?.apply(GRID, &w);
        let out = apply(1, 2., 0.5)?;
        // Left and right columns never wrap around. The same displacement
        // applies to each hidden plane and excludes the two fixed actions.
        assert_eq!(out[18..26], [-5., -1., 4.5, 7., 11., 7.5, 101., -42.]);
        assert_eq!(out[26..34], [-4., 0., 5.5, 8., 12., 8.5, 102., -41.]);
        assert_eq!(out[106..114], [13.5, 10., 14., 16.5, 22., 26., 112., -31.]);
        assert_eq!(
            apply(0, 0., 1.)?[18..26],
            [5., 2., 4., 6., 8., 10., 101., -42.]
        );
        for i in (0..18).chain(114..w.len()) {
            assert_eq!(out[i].to_bits(), w[i].to_bits());
        }
        let copy = apply(usize::MAX, 1., 1.)?;
        assert!(w.iter().zip(copy).all(|(a, b)| a.to_bits() == b.to_bits()));
        Ok(())
    }

    #[test]
    fn square_value_projection_preserves_channels_and_scalar_outputs() -> Result<(), Error> {
        let grid = ResidualConfig {
            image: [5, 5, 1],
            ..GRID
        };
        let mut w = vec![-0.; grid.parameters()?];
        let start = w.len() - 25 * 4;
        for (i, v) in w[start..].iter_mut().enumerate() {
            *v = (i / 4).pow(2) as f32 + (i % 4) as f32;
        }
        let apply = |a, b| ValueSymmetry::new(a, b)?.apply(grid, &w);
        let projected = apply(1., 1.)?;
        let partial = apply(0.25, 0.5)?;
        assert!(
            w.iter()
                .zip(apply(0., 1.)?)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for &v in &partial[..start] {
            assert_eq!(v.to_bits(), (-0f32).to_bits());
        }
        for cells in [
            &[0, 4, 20, 24][..],
            &[1, 3, 5, 9, 15, 19, 21, 23],
            &[2, 10, 14, 22],
            &[6, 8, 16, 18],
            &[7, 11, 13, 17],
            &[12],
        ] {
            for k in 0..4 {
                let mean =
                    cells.iter().map(|i| w[start + i * 4 + k]).sum::<f32>() / cells.len() as f32;
                for &i in cells {
                    let index = start + i * 4 + k;
                    assert_eq!(projected[index], mean);
                    assert_eq!(partial[index], (w[index] * 0.75 + mean * 0.25) * 0.5);
                }
            }
        }
        assert_eq!(
            ValueSymmetry::new(1., 1.)?.apply(grid, &projected)?,
            projected
        );
        Ok(())
    }

    #[test]
    fn invalid_value_adjustments_are_rejected() -> Result<(), Error> {
        for x in [f32::NAN, -0.5, f32::INFINITY] {
            assert_eq!(ValueSymmetry::new(x, 1.), Err(Error::InvalidGain));
            assert_eq!(ValueSymmetry::new(0., x), Err(Error::InvalidGain));
        }
        assert_eq!(ValueSymmetry::new(1.1, 1.), Err(Error::InvalidGain));
        let rule = ValueSymmetry::new(1., 2.)?;
        assert_eq!(
            rule.apply(GRID, &vec![0.; GRID.parameters()?]),
            Err(Error::Dimensions)
        );
        let grid = ResidualConfig {
            image: [1, 1, 1],
            ..GRID
        };
        let mut w = vec![0.; grid.parameters()?];
        assert_eq!(rule.apply(grid, &w[1..]), Err(Error::Dimensions));
        *w.last_mut().unwrap() = f32::MAX;
        assert_eq!(rule.apply(grid, &w), Err(Error::Output));
        w[0] = f32::NAN;
        assert_eq!(
            ValueSymmetry::new(0., 1.)?.apply(grid, &w),
            Err(Error::Output)
        );
        Ok(())
    }

    #[test]
    fn invalid_calibration_never_changes_the_source() -> Result<(), Error> {
        for x in [f32::NAN, -0.5, f32::INFINITY] {
            assert_eq!(PolicyLocality::new(1, x, 1.), Err(Error::InvalidGain));
            assert_eq!(PolicyLocality::new(0, 0., x), Err(Error::InvalidGain));
        }
        let rule = PolicyLocality::new(0, 2., 1.)?;
        let small = ResidualConfig { actions: 5, ..GRID };
        assert_eq!(
            rule.apply(small, &vec![0.; small.parameters()?]),
            Err(Error::Dimensions)
        );
        let mut w = vec![0.; GRID.parameters()?];
        assert_eq!(rule.apply(GRID, &w[1..]), Err(Error::Dimensions));
        w[18] = f32::MAX;
        assert_eq!(rule.apply(GRID, &w), Err(Error::Output));
        assert_eq!(w[18], f32::MAX);
        w[18] = f32::NAN;
        assert_eq!(rule.apply(GRID, &w), Err(Error::Output));
        Ok(())
    }
}
