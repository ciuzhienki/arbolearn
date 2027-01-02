//! Synthetic forecasts for the two development families. Time runs forward.

use crate::serial::Row;

// Two invertible odd multiplications with invertible xor shifts.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn word(seed: u64, stream: u64, block: usize) -> u64 {
    let key = 0x9e37_79b9_7f4a_7c15u64.wrapping_add(((block as u64) << 4) | stream);
    mix(seed ^ mix(key))
}

// Sixteen successive cost differences retain every bit of a permuted label.
fn tariff(seed: u64, stream: u64, t: usize) -> i32 {
    ((word(seed, stream, t / 16) >> (4 * (t % 16))) & 15) as i32
}

fn row(p: i32, penalty: f64, rewards: [i32; 2], next: [i32; 2]) -> Row {
    Row {
        p: f64::from(p) / 64.,
        penalty,
        reward: rewards.map(|r| f64::from(r) / 128.),
        next: next.map(|q| f64::from(q) / 1024.),
    }
}

fn maintenance(seed: u64, h: usize, penalty: f64) -> (Vec<[Row; 2]>, [f64; 2], f64) {
    let site = word(seed, 0, 0);
    let wear = (site & 3) as i32;
    let phase = ((site >> 2) & 31) as usize;
    let initial = 48 + ((site >> 7) & 15) as i32;
    let rows = (0..h)
        .map(|t| {
            let block = (t + phase) / 32;
            let pulse = word(seed, 2, block);
            let load = 4 * (block % 2) as i32 + (pulse & 3) as i32;
            let crew = ((pulse >> 2) & 3) as i32;
            let fee = 32 * ((pulse >> 4) & 3) as i32 + tariff(seed, 1, t);
            let loss = 32 + 4 * load;
            let income = 96 + 10 * load;
            [
                row(
                    4 + 2 * crew,
                    penalty,
                    [-loss, -loss - 96 - fee],
                    [2 + crew, 12 + 4 * crew + 3 * wear],
                ),
                row(
                    1 + wear,
                    penalty,
                    [income, income - 32 - fee],
                    [1024 - (5 + wear + 3 * load), 1024 - (3 + load)],
                ),
            ]
        })
        .collect();
    (rows, [-0.5, 0.5], f64::from(initial) / 64.)
}

fn capacity(seed: u64, h: usize, penalty: f64) -> (Vec<[Row; 2]>, [f64; 2], f64) {
    let site = word(seed, 4, 0);
    let size = (site & 3) as i32;
    let length = 4 + ((site >> 2) & 7) as usize;
    let phase = ((site >> 5) & 255) as usize % length;
    let initial = 16 + ((site >> 13) & 31) as i32;
    let rows = (0..h)
        .map(|t| {
            let block = (t + phase) / length;
            let pulse = word(seed, 6, block);
            let demand = 4 * (block % 2) as i32 + (pulse & 3) as i32;
            let shock = ((pulse >> 2) & 3) as i32;
            let ramp = 4 * ((pulse >> 4) & 3) as i32;
            let price = (word(seed, 7, t / 4) & 15) as i32;
            let margin = 32 * demand - 120 + price;
            let fee = tariff(seed, 5, t);
            [
                row(
                    16,
                    penalty,
                    [0, -96 - 32 * size - fee],
                    [16 * (1 + shock), 16 * (12 + ramp)],
                ),
                row(
                    48,
                    penalty,
                    [margin - 48 - 8 * size - fee, margin],
                    [16 * (48 - ramp), 16 * (63 - shock)],
                ),
            ]
        })
        .collect();
    let close = -32 - 8 * size;
    (
        rows,
        [0., f64::from(close) / 128.],
        f64::from(initial) / 64.,
    )
}

/// Return H chronological pairs, state payoffs after H moves, and P(initial state 1).
pub fn model(family: u8, seed: u64, h: usize, penalty: f64) -> (Vec<[Row; 2]>, [f64; 2], f64) {
    assert!(h > 0 && penalty.is_finite() && penalty > 0.);
    match family {
        0 => maintenance(seed, h, penalty),
        1 => capacity(seed, h, penalty),
        _ => panic!("unknown development family"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(row: Row, p: i32, pay: [i32; 2], to: [i32; 2]) {
        assert_eq!(row.p * 64., f64::from(p));
        assert_eq!(row.reward.map(|r| r * 128.), pay.map(f64::from));
        assert_eq!(row.next.map(|q| q * 1024.), to.map(f64::from));
    }

    #[test]
    fn hand_rows() {
        let (m, end, start) = model(0, 0, 1, 0.25);
        assert_eq!((end, start), ([-0.5, 0.5], 57. / 64.));
        check(m[0][0], 10, [-32, -232], [5, 33]);
        check(m[0][1], 4, [96, -40], [1016, 1021]);
        let (c, end, start) = model(1, 0, 1, 0.25);
        assert_eq!((end, start), ([0., -0.25], 41. / 64.));
        check(c[0][0], 16, [0, -106], [16, 384]);
        check(c[0][1], 48, [-177, -119], [576, 1008]);
    }

    #[test]
    fn domain_and_prefixes() {
        for family in [0, 1] {
            for seed in (0..32).chain([u64::MAX]) {
                let (rows, terminal, initial) = model(family, seed, 2048, 0.25);
                assert_eq!(rows.len(), 2048);
                assert!(initial > 0. && initial < 1.);
                for (k, pairs) in rows.as_chunks::<16>().0.iter().enumerate() {
                    let mut recovered = 0u64;
                    for (i, pair) in pairs.iter().enumerate() {
                        let [a, b] = pair[0].reward;
                        recovered |= (((a - b) * 128.) as u64 & 15) << (4 * i);
                        for r in pair {
                            assert!(r.p > 0. && r.p < 1.);
                            assert_eq!(r.penalty, 0.25);
                            assert!(r.next.iter().all(|&q| q > 0. && q < 1.));
                            assert!(r.next[0] < r.next[1]);
                            assert!(r.reward.iter().all(|&x| x.abs() <= 3.));
                        }
                        if family == 0 {
                            assert!(pair[1].next[0] - pair[0].next[1] >= 962. / 1024.);
                        }
                    }
                    let stream = if family == 0 { 1 } else { 5 };
                    assert_eq!(recovered, word(seed, stream, k));
                }
                for h in [128, 512] {
                    let (prefix, end, start) = model(family, seed, h, 1. / 64.);
                    assert_eq!((end, start), (terminal, initial));
                    assert_eq!(prefix.len(), h);
                    for (a, b) in rows[..h].iter().flatten().zip(prefix.iter().flatten()) {
                        assert_eq!((a.p, a.reward, a.next), (b.p, b.reward, b.next));
                        assert_eq!(b.penalty, 1. / 64.);
                    }
                }
            }
        }
    }
}
