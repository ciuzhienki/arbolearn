//! Inspect the next batch with an identity readout outside the timed region.
//! The model and the optimizer that supplied the parameters stay untouched.

use super::{Result, Row};
use arbolearn_burn::{Device, Mlp, MlpWeights, Network};
use burn::tensor::{Tensor, TensorData};

pub(super) fn read(mut weights: MlpWeights, rows: &[Row], device: &Device) -> Result<Vec<u64>> {
    // Reuse the worker's actual hidden projection, bias, and ReLU. Multiplication by the identity introduces no rounding on finite positive activations. Only their signs matter here.
    let d = weights.inputs;
    let h = weights.hidden;
    let start = (d + 1) * h;
    weights.data.truncate(start);
    weights.data.resize(start + (h + 1) * h, 0.);
    for i in 0..h {
        *weights
            .data
            .get_mut(start + i * (h + 1))
            .ok_or("identity")? = 1.;
    }
    weights.outputs = h;
    let model = Mlp::from_weights(&weights, device)?;
    let input = rows.iter().flat_map(|row| row.0.iter().copied()).collect();
    let x = Tensor::from_data(
        TensorData::new(input, [rows.len(), d]),
        &device.clone().autodiff(),
    );
    let values = model
        .forward(x)
        .try_into_data()?
        .try_into_vec::<f32>()
        .map_err(|_| "expected f32 hidden units")?;
    pack(&values, rows.len(), h)
}

pub(super) fn pack(values: &[f32], rows: usize, h: usize) -> Result<Vec<u64>> {
    if rows.checked_mul(h) != Some(values.len()) || values.iter().any(|x| !x.is_finite() || *x < 0.)
    {
        return Err("invalid ReLU snapshot".into());
    }
    Ok(values
        .chunks(64)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0, |bits, (i, &x)| bits | (u64::from(x > 0.) << i))
        })
        .collect())
}

#[test]
fn switches_have_row_major_little_endian_bits_and_zero_padding() -> Result<()> {
    let mut values = vec![0.; 63];
    values.extend([1., -0., 2.]);
    assert_eq!(pack(&values, 2, 33)?, [1 << 63, 2]);
    assert!(pack(&values, 3, 33).is_err());
    assert!(pack(&[f32::NAN], 1, 1).is_err());
    assert!(pack(&[-0.1], 1, 1).is_err());
    Ok(())
}
