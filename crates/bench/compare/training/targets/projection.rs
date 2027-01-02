// Append to the joint module in a disposable narrow worker only.
fn compare_projection(
    location: (usize, usize, usize, usize),
    layer: usize,
    kind: &str,
    original: &[f32],
    candidate: &[f32],
) {
    let (step, rows, start, total) = location;
    assert_eq!(original.len(), candidate.len());
    assert_eq!(original.len() % rows, 0);
    let width = original.len() / rows;
    let mut first = None;
    let mut count = 0;
    let mut largest = 0.0_f64;
    for (i, (&a, &b)) in original.iter().zip(candidate).enumerate() {
        if a.to_bits() != b.to_bits() {
            first.get_or_insert((i as i64, a.to_bits(), b.to_bits()));
            count += 1;
            largest = largest.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    let (i, a, b) = first.unwrap_or((-1, 0, 0));
    eprintln!(
        "projection {step} {rows} {start} {total} {layer} {width} {kind} {count} {largest:.10e} {i} {a} {b}"
    );
}

impl Batch {
    pub(in crate::dqn) fn probe_projection(
        model: &crate::Mlp,
        steps: &[crate::dqn::PreparedBatch],
        joined: &Tensor<2>,
        device: &Device,
    ) -> Result<(), Error> {
        use crate::_network::{matrix, read};
        let [total, width] = joined.dims();
        let all_input = read(joined.clone())?;
        let all = model.projection_layers(joined.clone())?;
        let host = [read(all[0].clone())?, read(all[1].clone())?];
        let mut begin = 0;
        for (index, step) in steps.iter().enumerate() {
            let data = step.data.single().ok_or(Error::Dimensions)?;
            let Some(next) = &data.successors else {
                continue;
            };
            let [rows, cols] = next.next.dims();
            assert_eq!(cols, width);
            let part = read(next.next.clone())?;
            let end = begin + rows;
            assert!(
                part.iter()
                    .zip(&all_input[begin * width..end * width])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let direct = model.projection_layers(next.next.clone())?;
            let repeat = model.projection_layers(next.next.clone())?;
            let reload = model.projection_layers(matrix(part.clone(), width, device))?;
            let mut zeros = part;
            zeros.resize(total * width, 0.);
            let padded = model.projection_layers(matrix(zeros, width, device))?;
            for layer in 0..2 {
                let expected = read(direct[layer].clone())?;
                let width = all[layer].dims()[1];
                let chunk = &host[layer][begin * width..end * width];
                let viewed = read(all[layer].clone().narrow(0, begin, rows))?;
                let point = (index, rows, begin, total);
                for (tag, other) in [("repeat", &repeat), ("reload", &reload)] {
                    compare_projection(point, layer, tag, &expected, &read(other[layer].clone())?);
                }
                compare_projection(point, layer, "joined", &expected, chunk);
                compare_projection(point, layer, "view", chunk, &viewed);
                compare_projection(
                    point,
                    layer,
                    "pad",
                    &expected,
                    &read(padded[layer].clone())?[..rows * width],
                );
            }
            begin = end;
        }
        assert_eq!(begin, total);
        Ok(())
    }
}
