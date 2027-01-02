//! Reconstruct both blocks of 252 training and 84 reserved sweeps independently of the worker.

use std::io::{self, Read, Write};

fn tally(seed: &mut u64, limits: &[u64], all: &mut [u16; 90], subset: Option<&mut [u16; 90]>) {
    let mut subset = subset;
    for pass in 1..=if subset.is_some() { 252 } else { 84 } {
        for (i, &limit) in limits.iter().enumerate() {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let a = (*seed ^ (*seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let b = (a ^ (a >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let hit = u16::from(((b ^ (b >> 31)) >> 11) < limit);
            all[i] += hit;
            if let Some(ref mut matched) = subset
                && pass % 3 == 0
            {
                matched[i] += hit;
            }
        }
    }
}

fn main() -> io::Result<()> {
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    assert!(raw.len().is_multiple_of(736));
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in raw.as_chunks::<736>().0 {
        let mut words = row.as_chunks::<8>().0.iter().copied();
        let mut x = u64::from_le_bytes(words.next().unwrap());
        let mut v = u64::from_le_bytes(words.next().unwrap());
        let limits: Vec<u64> = words
            .map(|w| (f64::from_le_bytes(w) * (1u64 << 53) as f64).ceil() as u64)
            .collect();
        let [mut training, mut matched, mut reserved] = [[0u16; 90]; 3];
        for _ in 0..2 {
            tally(&mut x, &limits, &mut training, Some(&mut matched));
            tally(&mut v, &limits, &mut reserved, None);
            for value in [training, matched, reserved].into_iter().flatten() {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
