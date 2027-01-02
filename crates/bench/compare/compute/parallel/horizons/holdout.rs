//! Third family. Keep separate from both open generators until final evaluation.

use crate::serial::Row;

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn word(seed: u64, stream: u64, block: usize) -> u64 {
    let key = 0x9e37_79b9_7f4a_7c15u64.wrapping_add(((block as u64) << 4) | stream);
    mix(seed ^ mix(key))
}

pub fn model(family: u8, seed: u64, h: usize, penalty: f64) -> (Vec<[Row; 2]>, [f64; 2], f64) {
    assert_eq!(family, 2);
    assert!(h > 0 && penalty.is_finite() && penalty > 0.);
    let area = word(seed, 8, 0);
    let route = (area & 3) as i32;
    let phase = ((area >> 2) & 15) as usize;
    let initial = 16 + ((area >> 6) & 31) as i32;
    let rows = (0..h)
        .map(|t| {
            let k = (t + phase) / 16;
            let pulse = word(seed, 10, k);
            let busy = (t + k) % 2;
            let premium = 64 + 16 * (pulse & 3) as i32;
            let room = ((pulse >> 2) & 3) as i32;
            let queue = ((pulse >> 4) & 3) as i32;
            let fee = ((word(seed, 9, t / 16) >> (4 * (t % 16))) & 15) as i32;
            std::array::from_fn(|s| {
                let side = s as i32;
                let stay = 8 + 2 * route + queue + 3 * side;
                let permit = stay + 80 + 32 * room + 16 * side;
                let cost = 16 + 16 * (route + queue) + 8 * side + fee;
                let income = 24 + 8 * side + if s == busy { premium } else { 0 };
                Row {
                    p: 0.5,
                    penalty,
                    reward: [income, income - cost].map(|v| f64::from(v) / 128.),
                    next: [stay, permit].map(|v| {
                        let q = if s == 1 { v } else { 1024 - v };
                        f64::from(q) / 1024.
                    }),
                }
            })
        })
        .collect();
    (rows, [0.25, 0.], f64::from(initial) / 64.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_and_prefixes() {
        for seed in [0, 1, u64::MAX] {
            let (rows, end, initial) = model(2, seed, 2048, 0.25);
            assert_eq!(rows.len(), 2048);
            assert!(initial > 0. && initial < 1.);
            for (block, pairs) in rows.as_chunks::<16>().0.iter().enumerate() {
                let mut recovered = 0u64;
                for (i, pair) in pairs.iter().enumerate() {
                    let [a, b] = pair[0].reward;
                    recovered |= (((a - b) * 128.) as u64 & 15) << (4 * i);
                    assert!(pair[1].next[1] - pair[0].next[1] <= -619. / 1024.);
                    assert!(pair[0].next[0] > pair[0].next[1]);
                    assert!(pair[1].next[1] > pair[1].next[0]);
                    for row in pair {
                        assert_eq!(row.p, 0.5);
                        assert_eq!(row.penalty, 0.25);
                        assert!(row.next.iter().all(|p| *p > 0. && *p < 1.));
                        assert!(row.reward.iter().all(|r| r.abs() <= 3.));
                    }
                }
                assert_eq!(recovered, word(seed, 9, block));
            }
            for h in [128, 512] {
                let (other, terminal, start) = model(2, seed, h, 1. / 64.);
                assert_eq!((end, initial), (terminal, start));
                assert_eq!(other.len(), h);
                for (a, b) in rows[..h].iter().flatten().zip(other.iter().flatten()) {
                    assert_eq!((a.p, a.reward, a.next), (b.p, b.reward, b.next));
                    assert_eq!(b.penalty, 1. / 64.);
                }
            }
        }
    }
}
