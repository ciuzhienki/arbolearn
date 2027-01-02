//! Compare one shared forward with independent training and inference.
use crate::{
    _cube::eager_cuda,
    _network::{read, train},
    Device, Error, Mlp, MlpWeights, Network,
};
use burn::tensor::Tensor;

impl Mlp {
    // Materialize the suffix only to compare it with a separate call.
    fn forward_prefix(&self, all: &Tensor<2>, n: usize) -> Option<(Tensor<2>, Tensor<2>)> {
        let (scores, full) = self.forward_block(all, n)?;
        let [rows, _] = all.dims();
        Some((scores, full.narrow(0, n, rows - n)))
    }
}

// Small binary fractions give exact results for either GEMM shape.
fn model(device: &Device) -> Result<Mlp, Error> {
    Mlp::from_weights(
        &MlpWeights {
            inputs: 2,
            hidden: 3,
            outputs: 2,
            data: vec![
                1., -2., 0.5, -1., 1., 0.5, // hidden weights
                0., 1., -0.5, // hidden bias
                2., -1., 0.5, 2., -1., 1., // output weights
                0.25, -0.5, // output bias
            ],
        },
        device,
    )
}

fn gradients(net: &Mlp, scores: Tensor<2>) -> Result<Vec<Vec<f32>>, Error> {
    let [rows, _] = scores.dims();
    let dy = Tensor::<2>::from_floats(
        [[1., -2.], [2., 1.], [-3., 0.5], [0.5, -1.]],
        &scores.device(),
    )
    .narrow(0, 0, rows);
    let grads = (scores * dy).sum().backward();
    let mut values = Vec::new();
    for layer in [&net.hidden, &net.output] {
        let bias = layer.bias.as_ref().ok_or(Error::Dimensions)?;
        values.push(read(
            layer.weight.val().grad(&grads).ok_or(Error::NoGradient)?,
        )?);
        values.push(read(bias.val().grad(&grads).ok_or(Error::NoGradient)?)?);
    }
    Ok(values)
}

#[test]
fn scores_and_all_four_gradients_match_separate_forwards() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let plain = model(&d)?;
    let separate = train(plain.clone(), &d)?;
    let shared = train(plain.clone(), &d)?;
    let all = Tensor::<2>::from_floats([[1., 1.], [3., -1.], [-1., 2.], [2., -1.], [-3., -2.]], &d);
    for rows in [1, 3, 4] {
        let (scores, aux) = shared.forward_prefix(&all, rows).ok_or(Error::Dimensions)?;
        assert!(scores.is_autodiff() && scores.is_tracked());
        assert!(!aux.is_autodiff() && !aux.is_tracked());
        assert_eq!(aux.device(), d);
        assert_eq!(scores.dims(), [rows, 2]);
        assert_eq!(aux.dims(), [5 - rows, 2]);
        let expected = separate.forward(all.clone().narrow(0, 0, rows).autodiff());
        let suffix = plain.forward(all.clone().narrow(0, rows, 5 - rows));
        assert_eq!(read(aux)?, read(suffix)?);
        assert_eq!(
            read(scores.clone().inner())?,
            read(expected.clone().inner())?
        );
        assert_eq!(gradients(&shared, scores)?, gradients(&separate, expected)?);
    }
    Ok(())
}

#[test]
fn nonfinite_auxiliary_input_cannot_pollute_training_gradients() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    // A full-size backward with zero upstream weights still multiplies NaN by zero.
    let all = Tensor::<2>::from_floats([[1., 1.], [-1., 2.], [f32::NAN, 1.]], &d);
    let shared = train(model(&d)?, &d)?;
    let separate = train(model(&d)?, &d)?;
    let (scores, _) = shared.forward_prefix(&all, 2).ok_or(Error::Dimensions)?;
    let expected = separate.forward(all.narrow(0, 0, 2).autodiff());
    assert_eq!(gradients(&shared, scores)?, gradients(&separate, expected)?);
    Ok(())
}

#[test]
fn rejects_invalid_partitions_and_execution_contexts() -> Result<(), Error> {
    let d = Device::cuda(0);
    let all = Tensor::<2>::ones([3, 2], &d);
    let plain = model(&d)?;
    assert!(plain.forward_prefix(&all, 1).is_none());
    let net = train(plain, &d)?;
    if !eager_cuda(&d) {
        assert!(net.forward_prefix(&all, 1).is_none());
        return Ok(());
    }
    for rows in [0, 3, 4, usize::MAX] {
        assert!(net.forward_prefix(&all, rows).is_none());
    }
    assert!(net.forward_prefix(&all.clone().autodiff(), 1).is_none());
    assert!(net.forward_prefix(&Tensor::ones([3, 1], &d), 1).is_none());
    assert!(net.with_reductions().forward_prefix(&all, 1).is_none());
    Ok(())
}

#[test]
fn first_rows_keep_their_address_but_only_expose_the_requested_bytes() -> Result<(), Error> {
    use crate::_cube::Import;
    use burn::backend::Cuda;
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let raw = |t: Tensor<2>| Cuda::eager(t.try_into_primitive::<Cuda>().ok()?);
    for width in [3, 4] {
        let expected: Vec<f32> = (1..=3 * width).map(|n| n as f32).collect();
        let matrix = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(expected.clone(), [3, width]),
            &d,
        );
        let all = raw(matrix.clone()).ok_or(Error::Output)?;
        let row = super::first(&matrix, 1);
        let first = raw(row.clone()).ok_or(Error::Output)?;
        // CUDA may pad every row. Keep its pitch, never expose another
        // logical row, and keep holding the original during an update.
        assert_eq!(first.meta.strides(), all.meta.strides());
        assert_eq!(first.handle.size_in_used() * 3, all.handle.size_in_used());
        assert_eq!(
            first.handle.memory.clone().binding().id(),
            all.handle.memory.clone().binding().id()
        );
        assert_eq!(first.handle.offset_start, all.handle.offset_start);
        let pitch = all.meta.strides()[0];
        assert_eq!(
            first.handle.size_in_used(),
            (pitch * size_of::<f32>()) as u64
        );
        drop((first, all));
        let (visible, _) = expected.split_at(width);
        assert_eq!(read(row.clone())?, visible);
        assert_eq!(
            read(row + 1.)?,
            visible.iter().map(|x| x + 1.).collect::<Vec<_>>()
        );
        assert_eq!(
            read(super::first(&matrix.clone().transpose(), 1))?,
            expected.iter().copied().step_by(width).collect::<Vec<_>>()
        );
        assert_eq!(read(super::first(&super::first(&matrix, 2), 1))?, visible);
        assert_eq!(read(matrix)?, expected);
    }
    Ok(())
}

#[path = "../../../bench/q_control/projection_probe.rs"]
mod probe;
