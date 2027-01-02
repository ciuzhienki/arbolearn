//! Recreate each observation stream independently of the learner.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let mut cursor = &input[..];
    let mut out = io::BufWriter::new(io::stdout().lock());
    while !cursor.is_empty() {
        let mut word = [0; 8];
        cursor.read_exact(&mut word)?;
        let seed = u64::from_le_bytes(word);
        let mut half = [0; 2];
        cursor.read_exact(&mut half)?;
        let size = u16::from_le_bytes(half);
        assert!(matches!(size, 36 | 90));
        let mut hits = [[0u16; 90]; 2];
        let stride = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..size {
            cursor.read_exact(&mut word)?;
            let p = f64::from_le_bytes(word);
            cursor.read_exact(&mut half)?;
            let count = u16::from_le_bytes(half);
            assert!((0.0..=1.0).contains(&p) && matches!(count, 0 | 336 | 672));
            let limit = (p * (1u64 << 53) as f64).ceil() as u64;
            let mut state = seed.wrapping_add(stride.wrapping_mul(u64::from(i) + 1));
            let mut total = 0;
            for row in &mut hits {
                for _ in 0..count / 2 {
                    let a = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let b = (a ^ (a >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    total += u16::from(((b ^ (b >> 31)) >> 11) < limit);
                    state = state.wrapping_add(stride.wrapping_mul(u64::from(size)));
                }
                row[i as usize] = total;
            }
        }
        for row in hits {
            for n in &row[..size as usize] {
                out.write_all(&n.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
