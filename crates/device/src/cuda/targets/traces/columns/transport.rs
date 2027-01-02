//! Preserve the working precision while moving exact float32 or bfloat16 inputs
//! over the host link. Prepare the same dense CUDA snapshot so all
//! scans, including the compensated scan, share the usual kernels.

use super::{
    Buffer, Column, CudaTraceBatch, Error, Payload, RootStaging, TraceColumns, TraceUpload,
    cuts_in_quarters,
};
use cubecl::prelude::*;

// Widen bfloat16 bits without requiring native bfloat arithmetic.
// All nonzero words have normal float32 exponents.
#[cube]
fn decode<T: Numeric>(x: T, #[comptime] short: bool) -> f64 {
    if comptime![short] {
        let bits = u32::cast_from(x) << 16u32;
        f64::cast_from(f32::reinterpret(bits))
    } else {
        f64::cast_from(x)
    }
}

#[cube(launch)]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
fn expand<T: Numeric>(
    n: usize,
    active: usize,
    discount: f64,
    weight: f64,
    input: &[T],
    output: &mut [f64],
    #[comptime] planes: usize,
    #[comptime] retrace: bool,
    #[comptime] constant: bool,
    #[comptime] short: bool,
) {
    let i = ABSOLUTE_POS;
    if i < n {
        let slot = comptime![planes - 1] * n + i;
        if comptime![constant] {
            output[i] = decode::<T>(input[i], short);
            output[n + i] = discount;
            #[unroll]
            for j in 1..comptime![planes - 2] {
                output[(j + 1) * n + i] = decode::<T>(input[j * n + i], short);
            }
            output[slot] = if i < active { weight } else { 0. };
        } else {
            #[unroll]
            for j in 0..comptime![planes - 1] {
                output[j * n + i] = decode::<T>(input[j * n + i], short);
            }
            let mut p = decode::<T>(input[slot], short);
            if comptime![retrace] && i < active {
                let mu = decode::<T>(input[slot + n], short);
                p = if p >= mu { 1. } else { p / mu };
            }
            output[slot] = p;
        }
    }
}

pub(super) struct Packet<T> {
    block: Column<T>,
    planes: usize,
    off: bool,
    weights: Option<[f64; 2]>,
}

impl RootStaging {
    pub(super) fn narrow_traces<N>(
        &self,
        columns: &TraceColumns<'_, N>,
        planes: usize,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<Option<TraceUpload>, Error> {
        let n = columns.rewards.len();
        let lanes = columns.lanes;
        let off = columns.behavior.is_some();
        if !columns.may_narrow(planes, true, number) {
            return Ok(None);
        }
        let weights = columns.constant_weights(number);
        let constant = weights.is_some();
        let count = if constant {
            planes - 2
        } else {
            planes + usize::from(off)
        };
        if n > u32::MAX as usize / count || !constant && !columns.may_narrow(planes, false, number)
        {
            return Ok(None);
        }
        let snapshot = |input| TraceUpload {
            device: self.device(),
            lanes,
            len: n,
            input,
        };
        if columns.may_bfloat(planes, constant, number) {
            let mut block = Column::reserve(n * count, Some(self));
            if columns.write_bfloat(planes, constant, block.writable()?, number) {
                return Ok(Some(snapshot(Payload::Short(Packet {
                    block,
                    planes,
                    off,
                    weights,
                }))));
            }
        }
        let mut block = Column::reserve(n * count, Some(self));
        if !columns.write_narrow(planes, constant, block.writable()?, number) {
            return Ok(None);
        }
        Ok(Some(snapshot(Payload::Narrow(Packet {
            block,
            planes,
            off,
            weights,
        }))))
    }
}

impl<T: Numeric + bytemuck::Pod + Send + Sync> Packet<T> {
    pub(super) fn expand(
        self,
        device: usize,
        lanes: usize,
        n: usize,
        zero: impl Fn(&T) -> bool,
    ) -> Result<CudaTraceBatch, Error> {
        let Self {
            block,
            planes,
            off,
            weights,
        } = self;
        let data = block.values()?;
        let split = weights.is_none()
            && cuts_in_quarters(lanes, n, 1, |i| {
                data.get(n + i).is_some_and(&zero)
                    || data.get((planes - 1) * n + i).is_some_and(&zero)
            });
        let [discount, weight] = weights.unwrap_or_default();
        let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: device }).client();
        let packed = block.send(&client, device);
        crate::cuda::fence::flush(&client)?;
        let inputs = Buffer::allocate::<f64>(&client, n * planes);
        expand::launch::<T>(
            &client,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new(&client, 256),
            n,
            n - lanes,
            discount,
            weight,
            packed.arg(),
            inputs.arg(),
            planes,
            off && weights.is_none(),
            weights.is_some(),
            size_of::<T>() == 2,
        );
        Ok(CudaTraceBatch::with_inputs(client, lanes, n, inputs, split))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn constant_weight_packets_restore_the_terminal_row_and_ratio_exactly() -> Result<(), Error> {
        let pool = RootStaging::new(0, 16 << 20);
        // Neither the discount nor the first ratio has to fit in f32.
        let lanes = 17;
        let n = lanes * 1287;
        let m = n - lanes;
        let d = vec![0.971; n];
        let v: Vec<_> = (0..n).map(|i| ((i % 17) as f64 - 3.) / 8.).collect();
        let q: Vec<_> = (0..m).map(|i| ((i % 19) as f64 - 5.) / 16.).collect();
        for r in [0.5, f64::from(0.5001_f32)] {
            let rewards = vec![r; n];
            for shared in [true, false] {
                for ratio in [None, Some(0.7), Some(0.1)] {
                    let p = vec![0.43; m];
                    let mu = ratio.map(|x| vec![x; m]);
                    let data = TraceColumns {
                        lanes,
                        rewards: &rewards,
                        discounts: &d,
                        values: &v,
                        q: if shared { v.split_at(m).0 } else { &q },
                        target: &p,
                        behavior: mu.as_deref(),
                    };
                    let pending = pool.stage_traces(data, |&x| x)?;
                    match &pending.input {
                        Payload::Short(packet) if r == 0.5 => {
                            assert!(packet.weights.is_some());
                            assert_eq!(packet.block.values()?.len(), n * (packet.planes - 2));
                        }
                        Payload::Narrow(packet) if r != 0.5 => {
                            assert!(packet.weights.is_some());
                            assert_eq!(packet.block.values()?.len(), n * (packet.planes - 2));
                        }
                        _ => panic!("expected a compact packet with two scalar coefficients"),
                    }
                    let mut compact = pending.upload()?;
                    let mut dense = data.prepare()?.into_cuda(0);
                    for precise in [true, false] {
                        let read = |b: &mut CudaTraceBatch| {
                            if precise {
                                b.read_compensated(0.9, 0.75)
                            } else {
                                b.read(0.9, 0.75)
                            }
                        };
                        let got = read(&mut compact)?;
                        let expected = read(&mut dense)?;
                        assert_eq!(got.as_slice().len(), n);
                        assert!(
                            got.as_slice()
                                .iter()
                                .zip(expected.as_slice())
                                .all(|(x, y)| x.to_bits() == y.to_bits())
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn only_transport_is_narrowed_for_exact_network_outputs() -> Result<(), Error> {
        let pool = RootStaging::new(0, 32 << 20);
        for (b, steps) in [(17, 3999), (128, 1024)] {
            let n = b * steps;
            let m = n - b;
            let init = |k| {
                (0..n)
                    .map(|i| (i * k % 157) as f64 / 128. - 0.5)
                    .collect::<Vec<_>>()
            };
            let r = init(97);
            let v = init(19);
            let mut q = init(41);
            let mut p: Vec<_> = (0..m).map(|i| (i % 13) as f64 / 16.).collect();
            let mut mu: Vec<_> = (0..m).map(|i| (i % 7 + 1) as f64 / 8.).collect();
            p[10] = -0.;
            mu[11] = f64::from(f32::MIN_POSITIVE);
            let d = vec![0.9375; n];
            for shared in [false, true] {
                for off in [false, true] {
                    let data = TraceColumns {
                        lanes: b,
                        rewards: &r,
                        discounts: &d,
                        values: &v,
                        q: if shared { &v[..m] } else { &q[..m] },
                        target: &p,
                        behavior: off.then_some(&mu),
                    };
                    let planes = data.plane_count(|x| *x)?;
                    let mut narrow = pool
                        .narrow_traces(&data, planes, |x| *x)?
                        .ok_or(Error::Dimensions)?
                        .upload()?;
                    let mut full = data.prepare()?.into_cuda(0);
                    for (gamma, decay) in [(0.97, 0.85), (0.5, 0.), (1., 1.)] {
                        for precise in [false, true] {
                            let run = |batch: &mut CudaTraceBatch| {
                                if precise {
                                    batch.read_compensated(gamma, decay)
                                } else {
                                    batch.read(gamma, decay)
                                }
                            };
                            let a = run(&mut narrow)?;
                            let b = run(&mut full)?;
                            assert!(
                                a.as_slice()
                                    .iter()
                                    .zip(b.as_slice())
                                    .all(|(x, y)| x.to_bits() == y.to_bits())
                            );
                        }
                    }
                }
            }
            // Probe succeeds, but the end of Q needs all 24 significant
            // bits. The fallback must not expose any narrowed prefix.
            q[m - 3] = f64::from(0.5_f32.next_up());
            let mixed = TraceColumns {
                lanes: b,
                rewards: &r,
                discounts: &d,
                values: &v,
                q: &q[..m],
                target: &p,
                behavior: Some(&mu),
            };
            let mut snapshot = pool
                .narrow_traces(&mixed, 5, |&v| v)?
                .ok_or(Error::Dimensions)?
                .upload()?;
            let mut reference = mixed.prepare()?.into_cuda(0);
            assert_eq!(snapshot.run(0.97, 0.85)?, reference.run(0.97, 0.85)?);
            q[m - 3] = (1_f64 / 3.).next_down();
            let data = TraceColumns {
                lanes: b,
                rewards: &r,
                discounts: &d,
                values: &v,
                q: &q[..m],
                target: &p,
                behavior: Some(&mu),
            };
            assert!(pool.narrow_traces(&data, 5, |x| *x)?.is_none());
            let mut actual = pool.upload_traces(data, |x| *x)?;
            let mut expected = data.prepare()?.into_cuda(0);
            assert_eq!(actual.run(0.9, 0.75)?, expected.run(0.9, 0.75)?);
        }
        Ok(())
    }

    #[test]
    #[ignore = "compare lossless uploads with streaming the full columns"]
    #[allow(clippy::indexing_slicing)]
    fn compare_exact_transfers() -> Result<(), Error> {
        let pool = RootStaging::with_capacity(0, 64 << 20, 24);
        for (b, steps) in [
            (128, 128),
            (128, 256),
            (8, 8192),
            (4, 32768),
            (64, 2048),
            (4096, 32),
            (128, 2048),
        ] {
            let n = b * steps;
            let m = n - b;
            let col = |k| {
                (0..n)
                    .map(|i| (i * k % 157) as f64 / 256.)
                    .collect::<Vec<_>>()
            };
            let [r, v, q, p] = [19, 31, 41, 67].map(col);
            let d = vec![1.; n];
            let mu = vec![0.75; m];
            for off in [false, true] {
                let data = TraceColumns {
                    lanes: b,
                    rewards: &r,
                    discounts: &d,
                    values: &v,
                    q: &q[..m],
                    target: &p[..m],
                    behavior: off.then_some(&mu),
                };
                let reference = data.prepare()?.into_cuda(0).read(0.97, 0.85)?;
                let mut times: [Vec<f64>; 2] = Default::default();
                for round in 0..=64 {
                    for k in [round % 2, (1 + round) % 2] {
                        let start = Instant::now();
                        let mut batch = if k == 0 {
                            pool.stream(data, |x| *x, 1)?
                        } else {
                            let planes = data.plane_count(|x| *x)?;
                            pool.narrow_traces(&data, planes, |x| *x)?
                                .ok_or(Error::Dimensions)?
                                .upload()?
                        };
                        let result = batch.read(0.97, 0.85)?;
                        let ms = start.elapsed().as_secs_f64() * 1000.;
                        assert_eq!(result.as_slice(), reference.as_slice());
                        if round > 0 {
                            times[k].push(ms);
                        }
                    }
                }
                for (k, mut sample) in times.into_iter().enumerate() {
                    sample.sort_unstable_by(f64::total_cmp);
                    eprintln!(
                        "exact {b}x{steps} off={off} packed={k} median={:.4} p95={:.4}",
                        sample[31].midpoint(sample[32]),
                        sample[60]
                    );
                }
            }
        }
        Ok(())
    }
}
