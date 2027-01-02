//! Untimed checks on each uploaded batch and every consumed cache word.

use super::*;

fn words(gpu: &CudaTraceBatch, slots: usize, heads: usize) -> Result<Vec<u64>, Error> {
    let buffer = gpu.guesses.as_ref().ok_or(Error::Dimensions)?;
    assert_eq!(buffer.len, slots);
    let bytes = fence::read(&gpu.client, vec![buffer.handle.clone()])?
        .pop()
        .ok_or(Error::Dimensions)?;
    let result = HostColumn::new(bytes, buffer.len)?;
    let mut bits = Vec::new();
    for plane in result.as_slice().chunks_exact(heads) {
        // Slot zero in each lane has no reader.
        for word in &plane[gpu.lanes..] {
            assert!(word.is_finite());
            bits.push(word.to_bits());
        }
    }
    Ok(bits)
}

pub(super) fn compare<const P: bool>(c: &Case, rounds: usize) -> Result<(), Error> {
    assert_eq!(rounds, 1);
    let (width, _) = c.layout::<P>();
    let plan = (c.g, c.l, width, P);
    let heads = c.steps.div_ceil(width) * c.lanes;
    let slots = if P { 2 * heads } else { heads };
    let mut batch = [c.upload(), c.upload()];
    let reference = c.upload().sweep::<P>(c.g, c.l, 0)?;
    let mut snapshot = Vec::new();
    for pass in 0..3 {
        for (i, gpu) in batch.iter_mut().enumerate() {
            if pass == 1 {
                let poison = f64::from_bits(f64::NAN.to_bits() + 1 + i as u64);
                gpu.guesses = Some(Buffer::owned(&gpu.client, vec![poison; slots]));
                gpu.predicted = None;
            }
            assert_eq!(gpu.predicted, (pass == 2).then_some(plan));
            let result = if i == 0 {
                gpu.earlier::<P>(c.g, c.l)?
            } else {
                gpu.evaluate::<P>(c.g, c.l)?
            };
            assert_eq!(gpu.predicted, Some(plan));
            assert_eq!(gpu.planes, c.planes);
            assert!(!gpu.split);
            assert_eq!(result.as_slice().len(), c.lanes * c.steps);
            assert_eq!(result.as_slice().len(), reference.as_slice().len());
            for (x, y) in result.as_slice().iter().zip(reference.as_slice()) {
                assert!(x.is_finite());
                assert_eq!(x.to_bits(), y.to_bits());
            }
            let bits = words(gpu, slots, heads)?;
            assert_eq!(bits.len(), (1 + usize::from(P)) * (heads - c.lanes));
            if pass == 0 && i == 0 {
                snapshot = bits;
            } else {
                assert_eq!(bits, snapshot);
            }
        }
    }
    // Includes the independent check against the serial high words.
    work::report::<P>(c, &batch, reference.as_slice())?;
    println!("cache\t{}\t{}\t{}", c.id, c.lanes * c.steps, snapshot.len());
    Ok(())
}
