//! Refresh root noise without downloading a mask or uploading a draw
//! for each action. GPU unsigned arithmetic wraps modulo 2^64.

use cubecl::prelude::*;

// SplitMix64 and xoshiro256++ mirror arbolearn::Rng. Keep each lane in its
// own stream so a change in batch size cannot shift another lane.
#[cube]
fn mix(state: u64) -> u64 {
    let a = (state ^ (state >> 30u64)) * 0xbf58_476d_1ce4_e5b9u64;
    let b = (a ^ (a >> 27u64)) * 0x94d0_49bb_1331_11ebu64;
    b ^ (b >> 31u64)
}

#[allow(clippy::manual_rotate, clippy::indexing_slicing)]
#[cube(launch)]
pub(super) fn fill<F: Float>(seed: u64, scale: f64, rows: usize, reals: &mut [F]) {
    let row = ABSOLUTE_POS;
    if row < rows {
        let stride = 0x9e37_79b9_7f4a_7c15u64;
        let z = (seed ^ row as u64) + stride;
        let mut a = mix(z);
        let mut b = mix(z + stride);
        let mut c = mix(z + stride + stride);
        let mut d = mix(z + stride + stride + stride);
        let width = (reals.len() - 3) / rows;
        for i in 0..width {
            let sum = a + d;
            let word = ((sum << 23u64) | (sum >> 41u64)) + a;
            let mid = ((word >> 11u64) as f64 + 0.5_f64) / 9007199254740992.0_f64;
            let u = mid.min(0.9999999999999999_f64);
            reals[3 + i * rows + row] = F::cast_from(-(-u.ln()).ln() * scale);
            let t = b << 17u64;
            c ^= a;
            d ^= b;
            b ^= c;
            a ^= d;
            c ^= t;
            d = (d << 45u64) | (d >> 19u64);
        }
    }
}

#[test]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
fn per_lane_draws_match_host_streams_across_wraps() {
    use crate::cuda::{Buffer, CudaDevice};
    use arbolearn::rng::Rng;

    let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
    let rows = 137usize;
    let width = 65;
    let scale = 0.8125;
    let mut initial = vec![0.; 3 + rows * width];
    initial[..3].copy_from_slice(&[0.125_f64, 4., -1.]);
    let reals = Buffer::upload(&client, &initial);
    for (seed, turn) in [(0, 0), (u64::MAX, 1), (12345678, u32::MAX)] {
        fill::launch::<f64>(
            &client,
            CubeCount::Static(rows.div_ceil(64) as u32, 1, 1),
            CubeDim::new(&client, 64),
            crate::rollout::root_seed(seed, turn, 0),
            scale,
            rows,
            reals.arg(),
        );
        let data = client.read_one(reals.handle.clone()).unwrap();
        let noise = f64::from_bytes(&data);
        assert_eq!(noise[..3], initial[..3]);
        for i in 0..rows {
            let mut rng = Rng::new(crate::rollout::root_seed(seed, turn, i as u32));
            for j in 0..width {
                let expected = rng.gumbel() * scale;
                let actual = noise[3 + j * rows + i];
                assert!(
                    (expected - actual).abs() <= 2e-14,
                    "turn {turn}, lane {i}, slot {j}, {expected} vs {actual}"
                );
            }
        }
    }
}
