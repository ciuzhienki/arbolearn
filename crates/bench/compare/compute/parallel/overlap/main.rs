// usage: overlap FIRST_BLOCK BLOCKS < words.bin > scores.bin
//! Emit signed ceilings in fixed order. Timings cover shared work by design.
mod contrast;
mod model;
#[cfg(test)]
mod tests;

use contrast::{estimate, width, METHODS};
use model::{generate, Design, Task, D, I, LABELS, PLANS, UNIT, WORDS};
use std::io::{self, Read, Write};
use std::time::Instant;

const VARIANTS: usize = 12;
const PER_BLOCK: usize = 8;
const LIMIT: usize = 4096;
const PACKET_BYTES: usize = 4 * METHODS * VARIANTS;
const USAGE: &str = "usage: overlap FIRST_BLOCK BLOCKS < words.bin > scores.bin";

type Times = [[u128; 2]; PLANS.len()];

fn packet(task: Task, words: &[I; WORDS], time: &mut Times) -> [[i32; METHODS]; VARIANTS] {
    let mut scores = [[0; METHODS]; VARIANTS];
    let mut offset = 0;
    for (index, plan) in PLANS.into_iter().enumerate() {
        let start = Instant::now();
        let paths = generate(task, plan, words);
        let end = Instant::now();
        let next = offset + width(plan);
        let mut variant = 0;
        for sigma in [0, 1] {
            for forecast in [-UNIT, UNIT] {
                for error in [-UNIT / 2, 0, UNIT / 2] {
                    let records = paths.map(|p| p.expose(forecast + error, sigma));
                    let out = &mut scores[variant][offset..next];
                    estimate(plan, records, task.tilt, forecast, out);
                    if plan == Design::Mirror && !task.edge {
                        assert_eq!(out[0] > 0, task.direction > 0);
                    }
                    variant += 1;
                }
            }
        }
        time[index][0] += end.duration_since(start).as_nanos();
        time[index][1] += end.elapsed().as_nanos();
        offset = next;
    }
    assert_eq!(offset, METHODS);
    scores
}

fn run(first: usize, count: usize, mut input: impl Read, mut out: impl Write) -> io::Result<()> {
    let mut raw = [0u8; WORDS * 8];
    let mut encoded = [0u8; PACKET_BYTES];
    let mut time = [[0; 2]; PLANS.len()];
    let before = Instant::now();
    for _ in 0..count {
        for direction in [-1, 1] {
            for tilt in [2, 3] {
                for edge in [false, true] {
                    let task = Task {
                        tilt,
                        direction,
                        edge,
                    };
                    input.read_exact(&mut raw)?;
                    let words = std::array::from_fn(|j| {
                        let bytes = &raw[8 * j..8 * j + 8];
                        I::from(u64::from_le_bytes(bytes.try_into().unwrap())) % D
                    });
                    let scores = packet(task, &words, &mut time);
                    for (chunk, score) in encoded
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(scores.into_iter().flatten())
                    {
                        chunk.copy_from_slice(&score.to_le_bytes());
                    }
                    out.write_all(&encoded)?;
                }
            }
        }
    }
    if input.read(&mut [0u8])? != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "extra input"));
    }
    out.flush()?;
    let wall = before.elapsed().as_nanos();
    eprintln!("blocks\t{first}\t{count}\t{wall}");
    for (name, [generation, scoring]) in LABELS.into_iter().zip(time) {
        eprintln!(
            "design\t{name}\t{}\t{generation}\t{scoring}",
            PER_BLOCK * count
        );
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (Some(first), Some(count)) = (
        args.first().and_then(|s| s.parse::<usize>().ok()),
        args.get(1).and_then(|s| s.parse::<usize>().ok()),
    ) else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE));
    };
    if args.len() != 2 || first >= LIMIT || count == 0 || count > LIMIT - first {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE));
    }
    run(
        first,
        count,
        io::stdin().lock(),
        io::BufWriter::new(io::stdout().lock()),
    )
}
