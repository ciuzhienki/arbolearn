//! Untimed reconstruction of the inputs that each tile consumed.

use super::*;

fn read(client: &Client, buffer: &Buffer) -> Result<Vec<f64>, Error> {
    let bytes = fence::read(client, vec![buffer.handle.clone()])?
        .pop()
        .ok_or(Error::Dimensions)?;
    Ok(HostColumn::new(bytes, buffer.len)?.into_vec())
}

fn fingerprint(words: &[f64]) -> u64 {
    // A compact diagnostic only. Bitwise equality is checked before recording.
    words
        .iter()
        .fold(0_u64, |a, x| a.rotate_left(7).wrapping_add(x.to_bits()))
}

pub(super) fn report<const P: bool>(
    c: &Case,
    batch: &[CudaTraceBatch; 2],
    serial: &[f64],
) -> Result<(), Error> {
    let (width, horizon) = c.layout::<P>();
    let b = c.lanes;
    let t = c.steps;
    let tiles = t.div_ceil(width);
    let count = b * tiles;
    let slots = count * if P { 2 } else { 1 };
    let a = &batch[0];
    let client = &a.client;
    let saved = |gpu: &CudaTraceBatch| {
        assert_eq!(gpu.predicted, Some((c.g, c.l, width, P)));
        let buffer = gpu.guesses.as_ref().ok_or(Error::Dimensions)?;
        assert_eq!(buffer.len, slots);
        read(&gpu.client, buffer)
    };
    let old = saved(a)?;
    let local = saved(&batch[1])?;
    let proposal = Buffer::allocate::<f64>(client, slots);
    let markers = Buffer::allocate::<f64>(client, t * b);
    let blocks = count.div_ceil(64) as u32;
    kernels::heads::launch(
        client,
        CubeCount::Static(blocks, 1, 1),
        CubeDim::new(client, 64),
        b as u32,
        width as u32,
        horizon as u32,
        c.g,
        c.l,
        a.inputs.arg(),
        proposal.arg(),
        f64::MAX,
        c.planes,
        P,
        8,
    );
    kernels::verify::launch(
        client,
        CubeCount::Static(blocks, 1, 1),
        CubeDim::new(client, 64),
        b as u32,
        width as u32,
        c.g,
        c.l,
        f64::NAN,
        a.inputs.arg(),
        proposal.arg(),
        markers.arg(),
        f64::MAX,
        c.planes,
        P,
        8,
    );
    let guess = read(client, &proposal)?;
    let rows = read(client, &markers)?;
    let mut different = vec![false; count];
    let mut marked = vec![false; count];
    let mut changed = 0;
    let mut mismatches = 0;
    let mut low_only = 0;
    for i in b..count {
        let index = i / b * width * b + i % b;
        assert_eq!(old[i].to_bits(), serial[index].to_bits());
        assert_eq!(old[i].to_bits(), local[i].to_bits());
        let high = old[i].to_bits() != guess[i].to_bits();
        let mut low = false;
        if P {
            assert_eq!(old[count + i].to_bits(), local[count + i].to_bits());
            low = old[count + i].to_bits() != guess[count + i].to_bits();
        }
        low_only += usize::from(!high && low);
        different[i - b] = high || low;
        marked[i] = !rows[index].is_finite();
        changed += usize::from(different[i - b]);
        mismatches += usize::from(marked[i]);
    }
    let mut lanes = 0;
    let mut replay = 0;
    let mut old_warp = 0;
    let mut aligned = 0;
    let mut packed = 0;
    for first in (0..b).step_by(32) {
        let last = (first + 32).min(b);
        let mut live = 0;
        let mut longest = 0;
        let mut union = vec![false; tiles];
        for row in first..last {
            let before = replay;
            let failed = (row..count).step_by(b).any(|i| marked[i]);
            live += usize::from(failed);
            assert_eq!(failed, (row..count).step_by(b).any(|i| different[i]));
            for (j, seen) in union.iter_mut().enumerate() {
                let index = j * b + row;
                if different[index] || marked[index] {
                    replay += width.min(t - j * width);
                    *seen = true;
                }
            }
            longest = longest.max(replay - before);
        }
        packed += longest;
        lanes += live;
        old_warp += usize::from(live > 0) * t;
        for (j, seen) in union.iter().enumerate() {
            if *seen {
                aligned += width.min(t - j * width);
            }
        }
    }
    println!(
        "work\t{}\t{width}\t{horizon}\t{slots}\t{lanes}\t{changed}\t{mismatches}\t{low_only}\t{replay}\t{old_warp}\t{aligned}\t{packed}\t{:016x}",
        c.id,
        fingerprint(serial)
    );
    Ok(())
}
