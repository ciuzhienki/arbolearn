//! CPU row objectives. Only the score tensor participates in autodiff.
use super::{
    host::{policy_row, unit_huber},
    rows::Objective,
};
use burn::{
    backend::{BoolStore, DType, Flex, tensor::FloatTensor},
    tensor::{Bool, Int, Tensor, TensorData},
};
use burn_autodiff::Autodiff;

type Tracked = Autodiff<Flex>;

fn result(
    scores: FloatTensor<Tracked>,
    values: Vec<f32>,
    slope: FloatTensor<Flex>,
) -> Objective<Flex> {
    let rows = values.len();
    let value = FloatTensor::<Flex>::from_data(TensorData::new(values, [rows, 1]));
    Objective {
        input: scores,
        values: value,
        slope,
    }
}

pub(super) fn squared(scores: &Tensor<2>, targets: &Tensor<2>) -> Option<Objective<Flex>> {
    let shape = scores.dims();
    let input = scores.clone().try_into_primitive::<Tracked>().ok()?;
    let labels = targets.clone().inner().try_into_primitive::<Flex>().ok()?;
    if input.primitive().dtype() != DType::F32 || labels.dtype() != DType::F32 {
        return None;
    }
    let mut slope = input.primitive().to_contiguous();
    let labels = labels.to_contiguous();
    let mut values = Vec::with_capacity(shape[0] * shape[1]);
    for (x, y) in slope
        .storage_mut::<f32>()
        .iter_mut()
        .zip(labels.storage::<f32>())
    {
        let (value, slope) = super::host::squared_residual(*x - y);
        values.push(value);
        *x = slope;
    }
    Some(Objective {
        input,
        values: FloatTensor::<Flex>::from_data(TensorData::new(values, shape)),
        slope,
    })
}

pub(super) fn selected_huber(
    scores: &Tensor<2>,
    taken: &Tensor<2, Int>,
    targets: &Tensor<2>,
) -> Option<Objective<Flex>> {
    let [rows, width] = scores.dims();
    let scores = scores.clone().try_into_primitive::<Tracked>().ok()?;
    let taken = taken.clone().inner().try_into_primitive::<Flex>().ok()?;
    let labels = targets.clone().inner().try_into_primitive::<Flex>().ok()?;
    let inputs = scores.primitive().as_slice::<f32>()?.chunks_exact(width);
    let draws = taken
        .as_slice::<i32>()?
        .iter()
        .zip(labels.as_slice::<f32>()?);
    let mut values = Vec::with_capacity(rows);
    let mut slopes = vec![0.; rows.checked_mul(width)?];
    for ((row, grad), (&slot, &y)) in inputs.zip(slopes.chunks_exact_mut(width)).zip(draws) {
        let a = usize::try_from(slot).ok()?;
        let (loss, slope) = unit_huber(row.get(a)? - y);
        *grad.get_mut(a)? = slope;
        values.push(loss);
    }
    let slope = FloatTensor::<Flex>::from_data(TensorData::new(slopes, [rows, width]));
    Some(result(scores, values, slope))
}

pub(super) fn cross_entropy(
    scores: &Tensor<2>,
    targets: &Tensor<2>,
    mask: Option<&Tensor<2, Bool>>,
) -> Option<Objective<Flex>> {
    let [rows, width] = scores.dims();
    let scores = scores.clone().try_into_primitive::<Tracked>().ok()?;
    let labels = targets.clone().inner().try_into_primitive::<Flex>().ok()?;
    let mask = match mask {
        None => None,
        Some(mask) => {
            let bytes = mask.clone().inner().try_into_primitive::<Flex>().ok()?;
            if !matches!(
                bytes.dtype(),
                DType::Bool(BoolStore::Native | BoolStore::U8)
            ) {
                return None;
            }
            Some(bytes.to_contiguous())
        }
    };
    // The policy can be a strided view of a joint policy/value head.
    if scores.primitive().dtype() != DType::F32 || labels.dtype() != DType::F32 {
        return None;
    }
    let mut slopes = scores.primitive().to_contiguous();
    let labels = labels.to_contiguous();
    let mut masks = mask.as_ref().map(|m| m.storage::<u8>().chunks_exact(width));
    let mut values = Vec::with_capacity(rows);
    let storage = slopes.storage_mut::<f32>();
    let labels = labels.storage::<f32>().chunks_exact(width);
    for (row, target) in storage.chunks_exact_mut(width).zip(labels) {
        let loss = match &mut masks {
            Some(rows) => policy_row(row, target, rows.next()?.iter().map(|x| *x != 0), 1.),
            None => policy_row(row, target, std::iter::repeat_n(false, width), 1.),
        };
        values.push(loss.unwrap_or_else(|_| {
            // A failed row must never contribute a partially computed
            // derivative, including inside a staged optimizer step.
            row.fill(0.);
            f32::NAN
        }));
    }
    Some(result(scores, values, slopes))
}
