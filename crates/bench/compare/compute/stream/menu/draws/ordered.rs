//! Compute mean bootstrap quantiles in exactly the draw order supplied by Python.

use std::io::{ErrorKind::InvalidData, Read, Result, Write};

fn main() -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut header = [0_u8; 16];
    input.read_exact(&mut header)?;
    let [n, width, draws, order] = header
        .as_chunks::<4>()
        .0
        .first_chunk::<4>()
        .ok_or(InvalidData)?
        .map(|v| u32::from_le_bytes(v) as usize);
    if !(2..=1_024).contains(&n)
        || !(1..=108).contains(&width)
        || !(2..=200_000).contains(&draws)
        || !(1..=draws / 2).contains(&order)
    {
        return Err(InvalidData.into());
    }
    let mut rows = vec![vec![0.; width]; n];
    for val in rows.iter_mut().flatten() {
        let mut bytes = [0_u8; 8];
        input.read_exact(&mut bytes)?;
        *val = f64::from_le_bytes(bytes);
        if !val.is_finite() {
            return Err(InvalidData.into());
        }
    }
    let mut means = vec![vec![0.; draws]; width];
    let mut indices = vec![0_u8; 2 * n];
    let mut sums = vec![0.; width];
    for draw in 0..draws {
        sums.fill(0.);
        input.read_exact(&mut indices)?;
        for &bytes in indices.as_chunks::<2>().0 {
            let index = usize::from(u16::from_le_bytes(bytes));
            for (total, value) in sums.iter_mut().zip(rows.get(index).ok_or(InvalidData)?) {
                *total += value;
            }
        }
        for (column, total) in means.iter_mut().zip(&sums) {
            if !total.is_finite() {
                return Err(InvalidData.into());
            }
            *column.get_mut(draw).ok_or(InvalidData)? = total / n as f64;
        }
    }
    if input.read(&mut [0_u8; 1])? != 0 {
        return Err(InvalidData.into());
    }
    for column in &mut means {
        for index in [order - 1, draws - order] {
            let val = column.select_nth_unstable_by(index, f64::total_cmp).1;
            output.write_all(&val.to_le_bytes())?;
        }
    }
    output.flush()
}
