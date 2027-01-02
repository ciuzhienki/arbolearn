//! Fit a signed value as two opposite actions. The optional second
//! stage constrains the draw error on the same training set.

use super::*;

pub(super) struct Signed<const N: usize, const B: usize> {
    mean: Linear<N, 1>,
    correction: Option<Box<[f64; B]>>,
}

// The second pass can retain the linear correction, use the bounded
// prediction, or attenuate it near a draw. Feature zero is the original
// network value. Both passes use the same inputs when scoring a new row.
fn blend<const N: usize, const B: usize>(x: [f64; N], mean: f64) -> [f64; B] {
    const { assert!(B == N + 4 && N > 0) };
    let v = x[0];
    let mut row = [0.; B];
    row[..N].copy_from_slice(&x);
    row[N..].copy_from_slice(&[mean, mean * v.abs(), v * mean.abs(), mean * mean * mean]);
    row
}

impl<const N: usize, const B: usize> Signed<N, B> {
    pub(super) fn fit(
        rows: &[([f64; N], f64)],
        guard: Option<DrawLimit>,
        scope: &str,
    ) -> Result<Self> {
        let mean = Linear::fit_win_loss(rows, 0.25)?;
        let correction = if let Some(limit) = guard {
            let r = match limit {
                DrawLimit::Relative(r) => r,
                DrawLimit::Rms(_) => 0.,
            };
            let adjusted = rows
                .iter()
                .map(|&(x, y)| {
                    (
                        blend::<N, B>(x, mean.predict_win_loss(x)),
                        [y - r * x[0]],
                        y == 0.,
                    )
                })
                .collect::<Vec<_>>();
            let mut w = match limit {
                DrawLimit::Relative(_) => residual(adjusted, Some(r))?,
                DrawLimit::Rms(maximum) => Linear::fit_rms_limited(&adjusted, 0.25, maximum)?
                    .weights()
                    .map(|[x]| x),
            };
            w[0] += r;
            Some(Box::new(w))
        } else {
            None
        };
        let fitted = Self { mean, correction };
        if let Some(limit) = guard {
            let (kind, value) = match limit {
                DrawLimit::Relative(r) => ("relative", r),
                DrawLimit::Rms(m) => ("absolute", m),
            };
            let prefix = format!("draw_guard scope={scope} kind={kind} input={value}");
            if let Some((count, raw, rms)) = fitted.draw_errors(rows) {
                let maximum = match limit {
                    DrawLimit::Relative(r) => r * raw,
                    DrawLimit::Rms(m) => m,
                };
                let zero = fitted
                    .correction
                    .as_ref()
                    .is_some_and(|w| w.iter().all(|&x| x == 0.));
                println!(
                    "{prefix} draws={count} raw_rms={raw:.8} limit={maximum:.8} fitted_rms={rms:.8} zero_weights={zero}"
                );
            } else {
                println!("{prefix} draws=0 status=unconstrained");
            }
        }
        Ok(fitted)
    }

    // Report the actual calibrated predictions before clipping. The
    // original and adjusted heads use exactly the same set of draws.
    fn draw_errors(&self, rows: &[([f64; N], f64)]) -> Option<(usize, f64, f64)> {
        let mut count = 0;
        let (mut raw, mut fitted) = (0_f64, 0_f64);
        for &(x, y) in rows {
            if y == 0. {
                count += 1;
                raw = raw.hypot(x[0]);
                fitted = fitted.hypot(self.predict(x));
            }
        }
        (count > 0).then(|| {
            let norm = (count as f64).sqrt();
            (count, raw / norm, fitted / norm)
        })
    }

    pub(super) fn weights(&self) -> Vec<f64> {
        self.mean
            .weights()
            .iter()
            .map(|[x]| *x)
            .chain(self.correction.iter().flat_map(|w| w.iter().copied()))
            .collect()
    }

    pub(super) fn predict(&self, x: [f64; N]) -> f64 {
        let mean = self.mean.predict_win_loss(x);
        self.correction.as_ref().map_or(mean, |w| {
            blend::<N, B>(x, mean)
                .into_iter()
                .zip(w.iter())
                .map(|(x, a)| x * a)
                .sum()
        })
    }
}

#[test]
fn the_blend_preserves_the_linear_board_model_and_the_signed_mean() {
    let x: board::Inputs = std::array::from_fn(|i| (i as f64 - 5.) / 8.);
    for mean in [-1., -0.5, 0., 0.3, 1.] {
        let row = blend::<_, { board::WIDTH + 4 }>(x, mean);
        assert_eq!(&row[..board::WIDTH], &x);
        assert_eq!(row[board::WIDTH], mean);
        let flipped = blend::<_, { board::WIDTH + 4 }>(x.map(|f| -f), -mean);
        assert_eq!(flipped, row.map(|f| -f));
    }
}

#[test]
fn draw_errors_measure_the_calibrated_head_and_only_marked_rows() -> Result<()> {
    let mut rows = vec![([0.8, 1.], 1.); 64];
    let fit = |rows: &[([f64; 2], f64)], bound| {
        Signed::<2, 6>::fit(rows, Some(DrawLimit::Rms(bound)), "root")
    };
    assert!(fit(&rows, 0.)?.draw_errors(&rows).is_none());
    rows.extend([([0.8, 1.], 0.); 4]);
    for bound in [0., 0.25, 0.5, 1.] {
        let model = fit(&rows, bound)?;
        let (count, raw, rms) = model.draw_errors(&rows).ok_or("missing draw errors")?;
        assert_eq!(count, 4);
        assert!((raw - 0.8).abs() < 1e-14);
        assert!((rms - model.predict([0.8, 1.]).abs()).abs() < 1e-14);
        assert!(rms <= bound + 1e-14);
        if bound < 1. {
            assert!((rms - bound).abs() < 1e-10);
        }
    }
    let draws = [([0.1, 1.], 0.), ([-0.3, 1.], 0.)];
    let model = fit(&draws, 0.5)?;
    assert_eq!(model.draw_errors(&draws).map(|d| d.2), Some(0.));
    Ok(())
}
