//! Expand both stages with signed 128-bit values and explicit action rows.
use super::market::{Hub, Lane, Network};
use super::reduce::Decision;

pub fn solve(network: &Network, prices: &[u8]) -> Vec<[Decision; 3]> {
    assert_eq!(network.slots(), prices.len());
    assert!(prices.iter().all(|&x| x <= 15));
    network
        .lanes()
        .chunks_exact(network.width())
        .zip(prices.chunks_exact(network.width()))
        .map(|(lanes, quotes)| direct(network.hubs(), lanes, quotes))
        .collect()
}

// Evaluate both branches and both local choices before integrating prices.
pub fn direct(hubs: &[Hub], offers: &[Lane], prices: &[u8]) -> [Decision; 3] {
    assert_eq!(offers.len(), prices.len());
    assert!(!offers.is_empty());
    let transfer = |h: Hub, r| {
        let a = i128::from(h.base);
        let b = a + 12 * i128::from(h.express);
        let p = 1_i128 << ((b - a) / 12);
        match r {
            0 => (a + b) / 2,
            1 => a.max(b),
            _ => {
                assert_eq!((a + p * b) % (1 + p), 0);
                (a + p * b) / (1 + p)
            }
        }
    };
    std::array::from_fn(|r| {
        let mut q = Vec::new();
        let mut weight = Vec::new();
        for (lane, &fee) in offers.iter().zip(prices) {
            let score = lane
                .hubs
                .iter()
                .map(|&i| transfer(hubs[i as usize], r) - i128::from(fee))
                .sum::<i128>();
            assert_eq!(score % 2, 0);
            let score = score / 2;
            q.push(score);
            weight.push(
                i128::from(lane.prior)
                    * if r == 2 {
                        2_i128.pow((score + 15) as u32)
                    } else {
                        1
                    },
            );
        }
        let first = |values: &[i128]| {
            let top = values.iter().max().unwrap();
            values.iter().position(|x| x == top).unwrap()
        };
        let best = first(&q);
        if r == 1 {
            weight.fill(0);
            weight[best] = 1;
        }
        Decision {
            numerator: q.iter().zip(&weight).map(|(x, p)| x * p).sum::<i128>() as i64,
            denominator: weight.iter().sum::<i128>() as u64,
            best: best as u16,
            mode: first(&weight) as u16,
        }
    })
}
