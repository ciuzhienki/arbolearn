//! Time state packing, segmentation detection, queue handoff and
//! readback separately. Use the same episode data for both schedules.
use super::*;

#[test]
#[ignore = "time CUDA staging on a dedicated device"]
#[allow(clippy::indexing_slicing)]
fn compare_state_submission() -> Result<(), Error> {
    let pool = RootStaging::with_capacity(0, 64 << 20, 24);
    let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: 0 }).client();
    let lanes = 128;
    let steps = 2048;
    let n = lanes * steps;
    state_inputs(lanes, steps, true, |states, cut, off| {
        let reference = states.prepare()?.into_cuda(0).read(0.97, 0.85)?;
        let mut records = [[const { Vec::new() }; 5], [const { Vec::new() }; 5]];
        for round in 0..100 {
            for k in 0..2 {
                let mode = (round + k) % 2;
                let start = Instant::now();
                // This comparison isolates submission of three dense planes.
                let input = states.transfer_with(
                    None,
                    |&x| x,
                    |&x| x,
                    |size| Column::reserve(size, Some(&pool)),
                    Column::writable,
                )?;
                let pack = Instant::now();
                let split = can_split(lanes, n, input.values()?);
                let detect = Instant::now();
                let inputs = input.send(&client, 0);
                if mode == 0 {
                    fence::flush(&client)?;
                }
                let mut batch =
                    CudaTraceBatch::with_inputs(client.clone(), lanes, n, inputs, split);
                let submit = Instant::now();
                let actual = batch.read(0.97, 0.85)?;
                let end = Instant::now();
                assert_eq!(actual.as_slice(), reference.as_slice());
                if round >= 4 {
                    for (samples, cost) in records[mode].iter_mut().zip([
                        pack - start,
                        detect - pack,
                        submit - detect,
                        end - submit,
                        end - start,
                    ]) {
                        samples.push(cost.as_secs_f64() * 1e6);
                    }
                }
            }
        }
        for (mode, record) in records.into_iter().enumerate() {
            print!("submit cut={cut} off={off} flush={}", mode == 0);
            for (stage, mut times) in ["pack", "detect", "queue", "read", "total"]
                .into_iter()
                .zip(record)
            {
                times.sort_unstable_by(f64::total_cmp);
                print!(
                    " {stage}={:.1}/{:.1}",
                    (times[47] + times[48]) / 2.,
                    times[91]
                );
            }
            println!();
        }
        Ok(())
    })
}
