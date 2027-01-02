//! Check the outcome counts against probabilities supplied independently by Python.

#[allow(dead_code)]
#[path = "../task.rs"]
mod task;
use std::io::{Read, Write};

fn main() -> std::io::Result<()> {
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data)?;
    let (packets, extra) = data.as_chunks::<728>();
    assert!(extra.is_empty());
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for packet in packets {
        let seed = u64::from_le_bytes(packet[..8].try_into().unwrap());
        let p = packet[8..].as_chunks::<8>().0;
        let mut count = [0u16; 90];
        for b in 0..2 {
            for k in 0..90 {
                let limit = f64::from_le_bytes(p[k]);
                for i in 336 * b..336 * (b + 1) {
                    count[k] += u16::from(task::draw(seed, i * 90 + k) < limit);
                }
                out.write_all(&count[k].to_le_bytes())?;
            }
        }
    }
    out.flush()
}
