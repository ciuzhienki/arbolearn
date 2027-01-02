//! Fuse the two output matrices and change feature order in a single pass.
//! The public layout always stores all policy rows followed by all value rows.
//! Each feature is indexed by pixel and then channel in both matrices.

use super::{Error, ResidualConfig};

// Read whole feature rows. One group preserves order. Multiple groups
// exchange the outer and inner feature dimensions with no scratch matrix.
fn rows(src: &[f32], width: usize, groups: usize) -> impl Iterator<Item = &[f32]> {
    (0..groups).flat_map(move |i| src.chunks_exact(width).skip(i).step_by(groups))
}

// All internal callers have already validated config.parameters().
pub(super) fn pack(c: ResidualConfig, flat: &[f32], planes: bool) -> Result<Vec<f32>, Error> {
    let features = c.image[0] * c.image[1] * c.width;
    if flat.len() != features * (c.actions + c.values) {
        return Err(Error::Dimensions);
    }
    let (policy, values) = flat.split_at(features * c.actions);
    let mut out = Vec::new();
    out.try_reserve_exact(flat.len())
        .map_err(|_| Error::Dimensions)?;
    let groups = if planes { c.width } else { 1 };
    for (p, v) in rows(policy, c.actions, groups).zip(rows(values, c.values, groups)) {
        out.extend_from_slice(p);
        out.extend_from_slice(v);
    }
    Ok(out)
}

#[cfg(any(feature = "cuda-fast", test))]
pub(super) fn append(
    c: ResidualConfig,
    packed: &[f32],
    planes: bool,
    out: &mut Vec<f32>,
) -> Result<(), Error> {
    let pixels = c.image[0] * c.image[1];
    let outputs = c.actions + c.values;
    if packed.len() != pixels * c.width * outputs {
        return Err(Error::Dimensions);
    }
    let groups = if planes { pixels } else { 1 };
    out.try_reserve(packed.len())
        .map_err(|_| Error::Dimensions)?;
    // Revisit the same rows in inverse feature order. Keep the policy
    // and value destinations adjacent to the preceding convolution data.
    for row in rows(packed, outputs, groups) {
        out.extend_from_slice(row.split_at(c.actions).0);
    }
    for row in rows(packed, outputs, groups) {
        out.extend_from_slice(row.split_at(c.actions).1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(width: usize, values: usize) -> ResidualConfig {
        ResidualConfig {
            image: [5, 7, 3],
            width,
            blocks: 1,
            actions: 36,
            values,
        }
    }

    // Deliberately keep the two independent conversions as a timing
    // and correctness reference for the fused layout.
    fn transpose(src: &[f32], inner: usize, width: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(src.len());
        for i in 0..inner {
            for row in src.chunks_exact(width).skip(i).step_by(inner) {
                out.extend_from_slice(row);
            }
        }
        out
    }

    fn separate(c: ResidualConfig, flat: &[f32]) -> Vec<f32> {
        let features = c.image[0] * c.image[1] * c.width;
        let (p, v) = flat.split_at(features * c.actions);
        let outputs = c.actions + c.values;
        let mut head = vec![0.; flat.len()];
        for ((row, p), v) in head
            .chunks_exact_mut(outputs)
            .zip(p.chunks_exact(c.actions))
            .zip(v.chunks_exact(c.values))
        {
            let (left, right) = row.split_at_mut(c.actions);
            left.copy_from_slice(p);
            right.copy_from_slice(v);
        }
        transpose(&head, c.width, outputs)
    }

    #[test]
    #[ignore = "time host conversion for a full weight upload and readback"]
    fn time_layouts() -> Result<(), Error> {
        use std::{hint::black_box, time::Instant};
        for width in [16, 32, 64, 96] {
            let c = ResidualConfig {
                image: [8, 8, 2],
                width,
                blocks: 2,
                actions: 65,
                values: 1,
            };
            let outputs = c.actions + c.values;
            let flat = (0..64 * width * outputs)
                .map(|x| x as f32)
                .collect::<Vec<_>>();
            let mut runs = [Vec::new(), Vec::new()];
            for round in 0..66 {
                for mode in [round % 2, (round + 1) % 2] {
                    let input = black_box(flat.as_slice());
                    let start = Instant::now();
                    let mut out = Vec::with_capacity(input.len());
                    if mode == 0 {
                        let packed = separate(c, input);
                        let unpacked = transpose(black_box(&packed), 64, outputs);
                        for row in unpacked.chunks_exact(outputs) {
                            out.extend(row.iter().take(c.actions));
                        }
                        for row in unpacked.chunks_exact(outputs) {
                            out.extend(row.iter().skip(c.actions));
                        }
                    } else {
                        let packed = pack(c, input, true)?;
                        append(c, black_box(&packed), true, &mut out)?;
                    }
                    let us = start.elapsed().as_secs_f64() * 1e6;
                    assert_eq!(out, flat);
                    if round >= 2 {
                        runs[mode].push(us);
                    }
                }
            }
            let [separate, fused] = runs.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[31] + v[32]) / 2.
            });
            eprintln!("channels={width} separate_us={separate:.3} fused_us={fused:.3}");
        }
        Ok(())
    }

    #[test]
    fn both_layouts_match_the_flat_coefficients_at_every_feature() -> Result<(), Error> {
        for c in [model(1, 1), model(9, 3), model(64, 1), model(4, 17)] {
            let pixels = c.image[0] * c.image[1];
            let features = pixels * c.width;
            let flat: Vec<_> = (0..features * (c.actions + c.values))
                .map(|i| f32::from_bits(i as u32))
                .collect();
            let (p, v) = flat.split_at(features * c.actions);
            for planes in [false, true] {
                let packed = pack(c, &flat, planes)?;
                for (slot, row) in packed.chunks_exact(c.actions + c.values).enumerate() {
                    let i = if planes {
                        (slot % pixels) * c.width + slot / pixels
                    } else {
                        slot
                    };
                    let (a, b) = row.split_at(c.actions);
                    assert_eq!(a, &p[i * c.actions..(i + 1) * c.actions]);
                    assert_eq!(b, &v[i * c.values..(i + 1) * c.values]);
                }
                let mut out = vec![-1.];
                append(c, &packed, planes, &mut out)?;
                assert_eq!(&out[1..], &flat);
                assert_eq!(out[0], -1.);
                assert_eq!(append(c, &[], planes, &mut out), Err(Error::Dimensions));
                assert_eq!(out.len(), flat.len() + 1);
                assert_eq!(pack(c, &flat[1..], planes), Err(Error::Dimensions));
            }
        }
        Ok(())
    }
}
