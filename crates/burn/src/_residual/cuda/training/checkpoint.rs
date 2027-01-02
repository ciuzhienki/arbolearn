//! Transfer the initial weights once, then hand the fitted model directly to search.

use super::{CudaDistillation, CudaResidual, Error, ResidualFit, TailAverage, data};
use crate::ResidualConfig;

/// A reset schedule with starting weights on the GPU. Consumed by [`Self::run`].
/// Dropping it cancels this fit. The next run initializes all buffers again.
#[must_use]
pub struct CudaFitRun<'a> {
    trainer: &'a mut CudaDistillation,
    plan: TailAverage,
}

/// The completed fit borrows the trainer's model. While search uses the
/// checkpoint, the trainer cannot overwrite its parameters. No optimizer
/// state or raw device pointer is exposed.
#[derive(Debug)]
pub struct CudaCheckpoint<'a> {
    model: &'a CudaResidual,
    losses: Vec<f32>,
}

impl CudaDistillation {
    /// Upload initial weights and reset Adam for one independent fit.
    /// Preparation completes before returning. Pass [`TailAverage::default`]
    /// for the last iterate. To time only training and validation, start a
    /// timer after this call and stop it after [`CudaFitRun::run`].
    ///
    /// # Errors
    ///
    /// Rejects invalid starting weights or averaging intervals and reports
    /// allocation, upload and synchronization failures.
    pub fn prepare_run(
        &mut self,
        weights: &[f32],
        plan: TailAverage,
    ) -> Result<CudaFitRun<'_>, Error> {
        let prepared = self.initialize(weights, plan);
        self.finish(prepared)?;
        Ok(CudaFitRun {
            trainer: self,
            plan,
        })
    }
}

impl<'a> CudaFitRun<'a> {
    /// Fit and validate the network. Downloads the loss history and
    /// checks the update count and the finiteness of every parameter.
    /// The weights stay on the device until [`CudaCheckpoint::export`].
    ///
    /// # Errors
    ///
    /// Reports nonfinite results and CUDA failures. A failed run returns
    /// no checkpoint and can be followed by a fresh preparation.
    pub fn run(self) -> Result<CudaCheckpoint<'a>, Error> {
        let t = self.trainer;
        let result = t.update_all(self.plan).and_then(|losses| {
            t.kernels.validate(&t.model, &mut t.invalid)?;
            Ok(losses)
        });
        let losses = t.finish(result)?;
        Ok(CudaCheckpoint {
            model: &t.model,
            losses,
        })
    }
}

impl CudaCheckpoint<'_> {
    /// The architecture and public input layout used for this fit.
    pub fn config(&self) -> ResidualConfig {
        self.model.config
    }

    /// One average per training batch, in update order.
    pub fn losses(&self) -> &[f32] {
        &self.losses
    }

    /// Evaluate on the training stream with the selected convolution
    /// math. The public observation layout is unchanged. Internal
    /// convolution order can affect rounding.
    pub fn model(&self) -> &CudaResidual {
        self.model
    }

    /// Download the fitted parameters in [`crate::ResidualNet::from_weights`]
    /// order and release the borrow of the trainer.
    ///
    /// # Errors
    ///
    /// Reports transfer errors and invalid parameters.
    pub fn export(self) -> Result<ResidualFit, Error> {
        Ok(ResidualFit {
            weights: data::export(self.model)?,
            losses: self.losses,
        })
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{
        CudaFitPlan, PolicyValue, ResidualNet, default_device,
        planning::{Encoded, Position},
    };

    fn config() -> ResidualConfig {
        ResidualConfig {
            image: [5, 7, 2],
            width: 16,
            blocks: 2,
            actions: 5,
            values: 1,
        }
    }

    fn batch(c: ResidualConfig) -> Encoded {
        let inputs = c.image.iter().product();
        let n = 9;
        Encoded {
            n,
            inputs,
            features: (0..n * inputs * 2)
                .map(|i| ((i * 11 + i / 7) % 103) as f32 / 60. - 0.8)
                .collect(),
            illegal: [false, true, false, true, false].repeat(n),
            probabilities: [0.3, 0., 0.1, 0., 0.6].repeat(n),
            values: [0.7].repeat(n),
            root_values: None,
        }
    }

    #[test]
    fn search_can_borrow_a_completed_fit_before_the_next_reset() -> Result<(), Error> {
        let c = config();
        let device = default_device();
        let model = ResidualNet::new(c, &device, 273)?;
        let weights = model.export()?;
        let evaluator = PolicyValue::indexed(model, 1, &device, 0.001)?.evaluator();
        let bad = ResidualConfig {
            image: [7, 5, 2],
            ..c
        };
        let swapped = PolicyValue::indexed(ResidualNet::new(bad, &device, 7)?, 1, &device, 0.001)?;
        let data = [batch(c), batch(c), batch(c)];
        let rates = [0.001; 3];
        let inputs = &data[0].features;
        let plan = TailAverage::new(2, 2)?;
        let rows = inputs
            .chunks_exact(data[0].inputs)
            .map(|features| Position {
                features,
                legal: &[4, 0, 2],
            })
            .collect::<Vec<_>>();
        for mut fit in [
            CudaDistillation::build(
                c,
                &data,
                &rates,
                0,
                CudaFitPlan::default(),
                Default::default(),
            )?,
            CudaDistillation::build(
                c,
                &data,
                &rates,
                0,
                CudaFitPlan::Winograd,
                Default::default(),
            )?,
        ] {
            fit.capture()?;
            assert!(matches!(
                fit.prepare_run(&weights, TailAverage::new(4, 1)?),
                Err(Error::InvalidInterval)
            ));
            assert!(matches!(fit.prepare_run(&[], plan), Err(Error::Dimensions)));
            // Discarding a prepared trial must leave no changes visible.
            let _cancelled = fit.prepare_run(&weights, plan)?;
            let reference = fit.fit_averaged(&weights, plan)?;
            let resident = fit.prepare_run(&weights, plan)?.run()?;
            assert_eq!(resident.config(), c);
            assert_eq!(reference.losses, resident.losses());
            assert!(matches!(
                swapped.evaluator().with_cuda_checkpoint(&resident),
                Err(Error::Dimensions)
            ));
            let borrowed = evaluator
                .clone()
                .with_cuda_checkpoint(&resident)?
                .with_batch_size(8)?;
            let result = borrowed.predict_indexed(&rows)?;
            let reconstructed = CudaResidual::from_weights(c, &reference.weights, 0)?;
            for len in [3, rows.len(), 1] {
                let x = &inputs[..len * data[0].inputs];
                let got = resident.model().predict(x)?;
                let expected = reconstructed.predict(x)?;
                assert_eq!(got.len(), expected.len());
                for (x, y) in got.iter().zip(expected) {
                    assert!((x - y).abs() <= 5e-4 * (1. + y.abs()), "{x} vs {y}");
                }
                for (entry, row) in result.iter().zip(got.as_chunks::<6>().0) {
                    assert_eq!(entry.policy[1], 0.);
                    assert_eq!(entry.policy[3], 0.);
                    assert!((entry.value[0] - f64::from(row[5])).abs() < 5e-4);
                }
            }
            drop(borrowed);
            assert_eq!(resident.export()?.weights, reference.weights);
            assert_eq!(fit.fit_averaged(&weights, plan)?.weights, reference.weights);
        }
        Ok(())
    }

    #[test]
    fn retained_weight_owner_blocks_reset_before_any_upload() -> Result<(), Error> {
        let c = config();
        let mut fit = CudaDistillation::build(
            c,
            &[batch(c)],
            &[0.001],
            0,
            CudaFitPlan::Winograd,
            Default::default(),
        )?;
        let zeros = vec![0.; c.parameters()?];
        let changed = vec![0.01; zeros.len()];
        fit.capture()?;
        data::upload(&mut fit.model, &zeros)?;
        let held = fit.model.weights.clone();
        assert!(matches!(
            fit.prepare_run(&changed, TailAverage::default()),
            Err(Error::Cuda("unconfirmed inference completion"))
        ));
        assert_eq!(data::export(&fit.model)?, zeros);
        drop(held);
        let trained = fit
            .prepare_run(&changed, TailAverage::default())?
            .run()?
            .export()?;
        assert_ne!(trained.weights, zeros);
        Ok(())
    }

    #[test]
    fn guard_checks_heads_and_filters_and_resets_the_flag() -> Result<(), Error> {
        let c = config();
        let mut fit = CudaDistillation::build(
            c,
            &[batch(c)],
            &[0.001],
            0,
            CudaFitPlan::Winograd,
            Default::default(),
        )?;
        let zero = vec![0.; c.parameters()?];
        for layer in 0..3 {
            data::upload(&mut fit.model, &zero)?;
            let params = super::super::Weights::edit(&mut fit.model.weights)?;
            let x = match layer {
                0 => &mut params.stem.data,
                1 => &mut params.blocks[1].1.data,
                _ => &mut params.head,
            };
            let end = x.len() - 1;
            fit.model
                .stream
                .memcpy_htod(&[f32::NAN], &mut x.slice_mut(end..))
                .unwrap();
            assert_eq!(
                fit.kernels.validate(&fit.model, &mut fit.invalid),
                Err(Error::Output)
            );
            data::upload(&mut fit.model, &zero)?;
            fit.kernels.validate(&fit.model, &mut fit.invalid)?;
        }
        Ok(())
    }
}
