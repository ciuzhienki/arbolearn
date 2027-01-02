//! Check outcome counts independently from the worker. A zero threshold means no observation.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    assert!(input.len().is_multiple_of(736));
    let mut out = io::BufWriter::new(io::stdout().lock());
    for packet in input.as_chunks::<736>().0 {
        let mut words = packet.as_chunks::<8>().0.iter().copied();
        let mut state = u64::from_le_bytes(words.next().unwrap());
        let m = u64::from_le_bytes(words.next().unwrap());
        assert!((1..=3).contains(&m));
        let limits: Vec<u64> = words
            .map(|w| (f64::from_le_bytes(w) * (1u64 << 53) as f64).ceil() as u64)
            .collect();
        let mut hits = [0u16; 90];
        for _ in 0..2 {
            for _ in 0..336 / m {
                for (count, limit) in hits.iter_mut().zip(&limits) {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    if *limit == 0 {
                        continue;
                    }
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
    out.flush()
}
