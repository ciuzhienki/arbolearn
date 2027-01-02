//! Restore the ordinary three-plane device representation. The data
//! plane and next-state values never change floating-point precision.

use super::{Buffer, Column, CudaTraceBatch, Error, cuts_in_quarters};
use cubecl::prelude::*;

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn expand(n: usize, input: &[f64], output: &mut [f64]) {
    let i = ABSOLUTE_POS;
    if i < n {
        let mask = u32::cast_from(input[2 * n + i / 8]);
        let bit = 1u32 << (i % 8) as u32;
        let discount = if mask & bit != 0u32 { 1.0f64 } else { 0.0f64 };
        let open = mask & (bit << 8u32) != 0u32;
        output[i] = input[i];
        output[n + i] = if open { discount } else { -discount };
        output[2 * n + i] = input[n + i];
    }
}

pub(super) fn upload(
    input: Column<f64>,
    device: usize,
    lanes: usize,
    n: usize,
) -> Result<CudaTraceBatch, Error> {
    let data = input.values()?;
    if data.len() != 2 * n + n.div_ceil(8) {
        return Err(Error::Dimensions);
    }
    let split = cuts_in_quarters(lanes, n, 1, |i| {
        data.get(2 * n + i / 8)
            .is_some_and(|&mask| (mask as u16) & (256 << (i % 8)) == 0)
    });
    let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: device }).client();
    let staged = input.staging().is_some();
    let packet = input.send(&client, device);
    if staged {
        crate::cuda::fence::flush(&client)?;
    }
    let inputs = Buffer::allocate::<f64>(&client, 3 * n);
    expand::launch(
        &client,
        CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
        CubeDim::new(&client, 256),
        n,
        packet.arg(),
        inputs.arg(),
    );
    Ok(CudaTraceBatch::with_inputs(client, lanes, n, inputs, split))
}

#[cfg(test)]
mod tests {
    use super::super::{Error, Payload, RootStaging, VTraceColumns};

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn long_state_masks_preserve_cuts_bootstraps_and_compensated_targets() -> Result<(), Error> {
        let lanes = 73;
        let n = lanes * 1801;
        let values = (0..n + lanes)
            .map(|i| (i % 661) as f64 / 661. - 0.25)
            .collect::<Vec<_>>();
        let rewards = (0..n)
            .map(|i| (i % 59) as f64 / 17. - 2.)
            .collect::<Vec<_>>();
        let flags = (0..n).map(|i| i % 31 == 0).collect::<Vec<_>>();
        let mut discounts = (0..n).map(|i| f64::from(i % 37 != 2)).collect::<Vec<_>>();
        let mut next = values[lanes..].to_vec();
        for i in 0..n {
            if discounts[i] == 0. {
                next[i] = f64::NAN;
            } else if flags[i] {
                next[i] = -9.;
            }
        }
        let pool = RootStaging::with_capacity(0, 64 << 20, 8);
        for d in [1., 0.75, -0.] {
            discounts[n - 1] = d;
            let states = VTraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &values[..n],
                next_values: &next,
                target: None,
                behavior: None,
                cuts: Some(&flags),
            };
            let upload = pool.state_traces(&states, None, |x| *x, |x| *x)?;
            assert_eq!(matches!(upload.input, Payload::Masks(_)), d == 1.);
            let mut batch = upload.upload()?;
            assert_eq!(batch.input_bytes(), 3 * n * size_of::<f64>());
            let mut reference = states.prepare()?.into_cuda(0);
            for (gamma, lambda) in [(0.97, 0.85), (1., 1.), (0., 0.)] {
                assert_eq!(batch.run(gamma, lambda)?, reference.run(gamma, lambda)?);
                assert_eq!(
                    batch.run_compensated(gamma, lambda)?,
                    reference.run_compensated(gamma, lambda)?
                );
            }
        }
        Ok(())
    }
}
