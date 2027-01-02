//! Replay sparse binary64 derivative vectors independent of the planner.
mod round;
use arbolearn::rng::Rng;
use std::io::{self, BufRead, Write};

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let line = row.unwrap();
        let mut iter = line
            .split_ascii_whitespace()
            .map(|w| w.parse::<u64>().unwrap());
        let seed = iter.next().unwrap();
        let h = iter.next().unwrap() as usize;
        let split = iter.next().unwrap() != 0;
        let mut values: Vec<f64> = iter.map(f64::from_bits).collect();
        let before: Vec<_> = values.iter().map(|x| x.to_bits()).collect();
        let mut rng = Rng::new(seed);
        let result = round::thin(&mut values, h, split, &mut rng);
        if result.is_none() {
            assert_eq!(
                before,
                values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(rng, Rng::new(seed));
        }
        for word in std::iter::once(result.map_or(2, u64::from))
            .chain(rng.state())
            .chain(values.into_iter().map(f64::to_bits))
        {
            out.write_all(&word.to_le_bytes()).unwrap();
        }
    }
}
