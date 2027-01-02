//! Count hits in consecutive SplitMix64 draws. Python supplies the event probabilities and checks rewards and successor counts independently of training.

use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut data = Vec::new();
    io::stdin().read_to_end(&mut data)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for record in data.as_chunks::<728>().0 {
        let mut words = record.as_chunks::<8>().0.iter().copied();
        let mut state = u64::from_le_bytes(words.next().unwrap());
        let cutoffs = words.map(|w| (f64::from_le_bytes(w) * (1u64 << 53) as f64).ceil() as u64);
        let mut hits = [0u16; 90];
        let limits: Vec<_> = cutoffs.collect();
        for _ in 0..2 {
            for _ in 0..336 {
                for (count, limit) in hits.iter_mut().zip(&limits) {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let a = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let b = (a ^ (a >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    *count += u16::from(((b ^ (b >> 31)) >> 11) < *limit);
                }
            }
            for x in hits {
                out.write_all(&x.to_le_bytes())?;
            }
        }
    }
    assert!(data.len().is_multiple_of(728));
    out.flush()
}
