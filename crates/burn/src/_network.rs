//! A batch of vectors in and a batch of real scores out.

use crate::{Device, Error};
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::nn::Linear;
use burn::tensor::{Tensor, TensorData};

use arbolearn::rng::Rng;

#[cfg(any(feature = "cpu-fast", test))]
pub(crate) mod activation;
pub(crate) mod dense;
pub(crate) mod heads;
#[cfg(feature = "cube-linear")]
pub(crate) mod rectifier;
mod weights;

// Shared NVRTC prelude for the packed residual trainer and MLP benchmark.
#[cfg(any(feature = "cuda-fast", test))]
pub(crate) fn cuda_training_source() -> String {
    let mut source = crate::_adam::cuda_source();
    source.push_str(include_str!("_network/activation.cu"));
    source
}

/// A model for fixed-width vectors. Given a matrix of `f32` inputs,
/// `forward` returns one row of `f32` scores per input, without a final
/// softmax. Internal layers can use other precisions.
///
/// To share a weight, register its parameter once and reuse it in
/// `forward`. Storing a clone in another field duplicates its Burn ID.
/// Learners reject these duplicates and non-finite floating-point
/// parameters, including frozen ones, before the first update.
pub trait Network: Module {
    fn inputs(&self) -> usize;
    fn outputs(&self) -> usize;
    fn forward(&self, input: Tensor<2>) -> Tensor<2>;

    /// Predict policy scores for the first rows and values for the last rows.
    /// Each requested shape is `[rows, outputs]`. The two row ranges cover
    /// the input and may overlap. The two widths sum to `self.outputs()`.
    ///
    /// The default splits one call to [`Network::forward`]. A network with
    /// separate projections can instead select rows after its shared trunk.
    /// Keep the same column order, values and gradients on the requested rows.
    ///
    /// # Errors
    ///
    /// Return [`Error::Dimensions`] for an empty dimension, an incorrect input
    /// width or incompatible head shapes. The default returns [`Error::Output`]
    /// if the joined output has an unexpected shape or element type.
    fn forward_heads(
        &self,
        input: Tensor<2>,
        policy: [usize; 2],
        value: [usize; 2],
    ) -> Result<(Tensor<2>, Tensor<2>), Error> {
        heads::joined(self, input, policy, value)
    }

    /// Number of dedicated value outputs, if fixed by the architecture. The policy learner checks this split when attaching a model. A single linear layer can leave the split up to the learner.
    fn value_outputs(&self) -> Option<usize> {
        None
    }

    /// Dimensions whose meaning would be lost by flattening. Checkpoints compare this sequence before loading any weights. Leave it empty when the tensor shapes and feature widths determine the layout.
    fn layout(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// One ReLU hidden layer and a linear output. Both layers use uniform initialization with bounds `±sqrt(6/(inputs + outputs))` and zero biases.
#[derive(Module, Debug)]
pub struct Mlp {
    #[module(skip)]
    reduce: bool,
    hidden: Linear,
    output: Linear,
}

// Burn removes a gradient by ParamId on the first visit. A second field
// with the same ID would silently keep stale weights. Only floating-point
// fields participate in Adam. Inspect the module once, outside the step.
pub(crate) fn check_parameters(model: &impl Module) -> Result<(), Error> {
    #[derive(Default)]
    struct Parameters {
        ids: std::collections::HashSet<ParamId>,
        duplicate: bool,
    }
    impl ModuleVisitor for Parameters {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.duplicate |= !self.ids.insert(param.id);
        }
    }
    let mut params = Parameters::default();
    model.visit(&mut params);
    if params.duplicate {
        return Err(Error::DuplicateParameter);
    }
    Ok(())
}

// A caller may reuse a trained model. Start a fresh autodiff graph even
// on the same device.
pub(crate) fn train<M: Module>(network: M, device: &Device) -> Result<M, Error> {
    check_parameters(&network)?;
    let model = network
        .valid()
        .to_device(&device.clone().autodiff())
        .train();
    // Ordinary Adam steps rely on finite initial weights. A masked head
    // or an unused frozen branch need never contribute to a finite loss.
    crate::_adam::parameters::validate_all(&model)?;
    Ok(model)
}

pub(crate) fn check_rate(rate: f64) -> Result<(), Error> {
    // Optimizers consume single precision even though the scheduling API
    // uses f64. Do not silently advance moments with a zero or infinite rate.
    let rate = rate as f32;
    if !rate.is_finite() || rate <= 0.0 {
        return Err(Error::InvalidRate);
    }
    Ok(())
}

pub(crate) fn check_width(n: usize) -> Result<(), Error> {
    if n == 0 || n > i32::MAX as usize {
        return Err(Error::Dimensions);
    }
    Ok(())
}

pub(crate) fn layer(
    input: usize,
    output: usize,
    device: &Device,
    rng: &mut Rng,
) -> Result<Linear, Error> {
    let n = input.checked_mul(output).ok_or(Error::Dimensions)?;
    let scale = (6.0 / (input as f64 + output as f64)).sqrt();
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| Error::Dimensions)?;
    data.extend((0..n).map(|_| ((2.0 * rng.open01() - 1.0) * scale) as f32));
    let weight = Tensor::from_data(TensorData::new(data, [input, output]), device);
    Ok(Linear {
        weight: Param::from_tensor(weight),
        bias: Some(Param::from_tensor(Tensor::zeros([output], device))),
    })
}

/// Frozen row-major parameters for small inference kernels. The two layers are stored as input matrix, hidden bias, output matrix, and output bias.
/// Each matrix uses the axis order `[input, output]`. All values are widened from the trained `f32` parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct MlpWeights {
    pub inputs: usize,
    pub hidden: usize,
    pub outputs: usize,
    pub data: Vec<f64>,
}

impl Mlp {
    /// Use explicit float32 products and sums in both layers. This avoids reduced-precision matrix multiplication on accelerators. The reduction order can still vary by device. It may cost extra time or temporary space. Enable the same mode before restoring a training checkpoint.
    #[must_use]
    pub fn with_reductions(mut self) -> Self {
        self.reduce = true;
        self
    }

    // The caller owns the ordinary device input in [training; auxiliary]
    // order. Reuse its prefix in the adjoint so the forward and backward
    // read the same input storage. Return all detached scores to let the
    // selector index the suffix without materializing a second tensor.
    #[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
    pub(crate) fn forward_block(
        &self,
        all: &Tensor<2>,
        train_rows: usize,
    ) -> Option<(Tensor<2>, Tensor<2>)> {
        let [rows, _] = all.dims();
        let device = all.device();
        if self.reduce
            || !(1..rows).contains(&train_rows)
            || device.is_autodiff()
            || !crate::_cube::eager_cuda(&device)
            || all.dtype() != burn::backend::DType::F32
        {
            return None;
        }
        let compatible = |d: Device| d.is_autodiff() && d == device;
        for layer in [&self.hidden, &self.output] {
            if !compatible(layer.weight.lazy_device())
                || !compatible(layer.bias.as_ref()?.lazy_device())
            {
                return None;
            }
        }
        let input = dense::first(all, train_rows).autodiff();
        let (hidden, full) = dense::prefix::<true>(&self.hidden, &input, all.clone())?;
        let (scores, full) = dense::prefix::<false>(&self.output, &hidden, full)?;
        scores.is_tracked().then_some((scores, full))
    }

    /// Import a frozen [`Self::export`] for inference or a fresh optimizer.
    /// Parameters are rounded to float32. A learner checkpoint also retains its optimizer and, where applicable, its target network.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions or parameters outside finite float32.
    pub fn from_weights(weights: &MlpWeights, device: &Device) -> Result<Self, Error> {
        let MlpWeights {
            inputs,
            hidden,
            outputs,
            data,
        } = weights;
        weights.validate()?;
        let mut values = data.iter().map(|&x| x as f32);
        let mut load = |from: usize, to: usize| {
            let matrix = values.by_ref().take(from * to).collect::<Vec<_>>();
            let bias = values.by_ref().take(to).collect::<Vec<_>>();
            Linear {
                weight: Param::from_tensor(Tensor::from_data(
                    TensorData::new(matrix, [from, to]),
                    device,
                )),
                bias: Some(Param::from_tensor(Tensor::from_data(
                    TensorData::new(bias, [to]),
                    device,
                ))),
            }
        };
        Ok(Self {
            reduce: false,
            hidden: load(*inputs, *hidden),
            output: load(*hidden, *outputs),
        })
    }

    /// Copy the weights to host memory for another runtime. Use a learner checkpoint instead to resume optimization.
    ///
    /// # Errors
    ///
    /// Rejects missing biases and non-finite or unreadable parameters.
    pub fn export(&self) -> Result<MlpWeights, Error> {
        let model = self.valid();
        let [inputs, hidden] = model.hidden.weight.val().dims();
        let mut data = Vec::new();
        for layer in [&model.hidden, &model.output] {
            let bias = layer.bias.as_ref().ok_or(Error::Dimensions)?;
            data.extend(read(layer.weight.val())?.into_iter().map(f64::from));
            data.extend(read(bias.val())?.into_iter().map(f64::from));
        }
        Ok(MlpWeights {
            inputs,
            hidden,
            outputs: model.outputs(),
            data,
        })
    }
    /// Generate the initial parameters from a local stream. Construction leaves backend random seeds alone.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] for invalid layer sizes.
    pub fn new(
        inputs: usize,
        hidden: usize,
        outputs: usize,
        device: &Device,
        seed: u64,
    ) -> Result<Self, Error> {
        for n in [inputs, hidden, outputs] {
            check_width(n)?;
        }
        let mut rng = Rng::new(seed);
        Ok(Self {
            reduce: false,
            hidden: layer(inputs, hidden, device, &mut rng)?,
            output: layer(hidden, outputs, device, &mut rng)?,
        })
    }
}

#[cfg(feature = "cuda-graph")]
impl crate::_capture::Snapshot for Mlp {
    const INDEPENDENT_ROWS: bool = true;

    fn snapshot(&self, device: &Device) -> Result<Self, Error> {
        let mut model = Self::from_weights(&self.export()?, device)?;
        model.reduce = self.reduce;
        Ok(model)
    }
}

impl Network for Mlp {
    fn inputs(&self) -> usize {
        let [n, _] = self.hidden.weight.val().dims();
        n
    }
    fn outputs(&self) -> usize {
        let [_, n] = self.output.weight.val().dims();
        n
    }
    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let hidden = dense::relu(&self.hidden, input, self.reduce);
        dense::linear(&self.output, hidden, self.reduce)
    }

    fn layout(&self) -> Vec<usize> {
        if self.reduce { vec![1] } else { Vec::new() }
    }
}

pub(crate) fn check_slots<S>(
    obs: &arbolearn::rl::Discrete<S, usize>,
    columns: usize,
) -> Result<(), Error> {
    obs.check_actions()?;
    if obs.actions.iter().any(|&a| a >= columns) {
        return Err(Error::ActionSlot);
    }
    Ok(())
}

pub(crate) fn check_features(features: &[f32], inputs: usize) -> Result<(), Error> {
    if features.len() != inputs || !all_finite(features) {
        return Err(Error::Observation);
    }
    Ok(())
}

// Reserve one complete host matrix, including when its rows come from
// separate observation and value batches. Callers append in input order.
pub(crate) fn row_buffer<T>(rows: usize, width: usize) -> Result<Vec<T>, Error> {
    let size = rows.checked_mul(width).ok_or(Error::Dimensions)?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(size)
        .map_err(|_| Error::Dimensions)?;
    Ok(buffer)
}

pub(crate) fn append(features: &[f32], inputs: usize, data: &mut Vec<f32>) -> Result<(), Error> {
    check_features(features, inputs)?;
    data.extend_from_slice(features);
    Ok(())
}

pub(crate) fn matrix(data: Vec<f32>, width: usize, device: &Device) -> Tensor<2> {
    let rows = data.len() / width;
    Tensor::from_data(TensorData::new(data, [rows, width]), device)
}

pub(crate) fn forward(model: &impl Network, input: Tensor<2>) -> Result<Tensor<2>, Error> {
    let [n, _] = input.dims();
    let values = model.forward(input);
    if values.dims() != [n, model.outputs()] || values.dtype() != burn::backend::DType::F32 {
        return Err(Error::Output);
    }
    Ok(values)
}

// Whole host buffers normally contain finite values. The bitwise fold lets the compiler check several lanes at once.
pub(crate) fn all_finite(values: &[f32]) -> bool {
    values.iter().fold(true, |ok, x| ok & x.is_finite())
}

pub(crate) fn read<const D: usize>(output: Tensor<D>) -> Result<Vec<f32>, Error> {
    let values = output
        .try_into_data()
        .map_err(|_| Error::Output)?
        .try_into_vec::<f32>()
        .map_err(|_| Error::Output)?;
    if all_finite(&values) {
        Ok(values)
    } else {
        Err(Error::Output)
    }
}

// A separate critic supplies the value, so normalize only the legal logits. Both categorical PPO and the indexed search model receive validated slot lists.
pub(crate) fn probabilities(
    logits: &[f32],
    legal: &[usize],
    output: &mut Vec<f64>,
) -> Result<(), Error> {
    output.resize(legal.len(), 0.);
    write_probabilities(logits, legal, output)
}

pub(crate) fn write_probabilities(
    logits: &[f32],
    legal: &[usize],
    output: &mut [f64],
) -> Result<(), Error> {
    if output.len() != legal.len() {
        return Err(Error::Dimensions);
    }
    for (x, &slot) in output.iter_mut().zip(legal) {
        *x = f64::from(*logits.get(slot).ok_or(Error::ActionSlot)?);
    }
    arbolearn::root::Rule::Boltzmann(1.)
        .normalize_scores(output)
        .map_err(|_| Error::Output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_scan_checks_each_lane_and_the_tail() {
        let mut data = [f32::from_bits(1); 129];
        data[..4].copy_from_slice(&[f32::MIN, f32::MAX, 0., -0.]);
        assert!(all_finite(&[]) && all_finite(&data));
        for i in 0..data.len() {
            let saved = data[i];
            for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                data[i] = x;
                assert!(!all_finite(&data));
            }
            data[i] = saved;
        }
    }

    #[test]
    fn an_imported_mlp_preserves_biases_and_checks_the_whole_buffer() {
        let d = crate::default_device();
        let net = Mlp::new(3, 7, 2, &d, 21).unwrap();
        let mut weights = net.export().unwrap();
        for (i, v) in weights.data.iter_mut().enumerate() {
            *v = f64::from(i as f32 / 23. - 0.2);
        }
        let loaded = Mlp::from_weights(&weights, &d).unwrap();
        assert_eq!(loaded.export().unwrap(), weights);
        let x = Tensor::<2>::from_data([[1_f32, 2., 3.], [0., 0., 0.]], &d);
        let y = read(loaded.with_reductions().forward(x)).unwrap();
        let c = &weights.data;
        let mut expected = vec![];
        for v in [[1., 2., 3.], [0., 0., 0.]] {
            let hidden = (0..7)
                .map(|j| (c[21 + j] + (0..3).map(|i| v[i] * c[i * 7 + j]).sum::<f64>()).max(0.))
                .collect::<Vec<_>>();
            for k in 0..2 {
                expected
                    .push(c[42 + k] + (0..7).map(|j| hidden[j] * c[28 + 2 * j + k]).sum::<f64>());
            }
        }
        for (actual, target) in y.into_iter().zip(expected) {
            assert!((f64::from(actual) - target).abs() < 2e-5);
        }
        for bad in [f64::INFINITY, f64::NAN, f64::MAX] {
            weights.data[43] = bad;
            assert!(matches!(
                Mlp::from_weights(&weights, &d),
                Err(Error::Output)
            ));
        }
        weights.data.pop();
        assert!(matches!(
            Mlp::from_weights(&weights, &d),
            Err(Error::Dimensions)
        ));
        weights.hidden = usize::MAX;
        assert!(matches!(
            Mlp::from_weights(&weights, &d),
            Err(Error::Dimensions)
        ));
    }
}
