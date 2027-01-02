//! A direct calculation without the fast reductions or stored row summaries.
use super::score::Three;

pub fn solve<const MATCH: bool>(d: &[u8], p: &[u8], x: &[u8], width: usize) -> Vec<Three> {
    assert!((2..=257).contains(&width));
    assert!((1..=4096).contains(&(d.len() / width)));
    assert!(d.iter().chain(x).all(|&a| a <= 15));
    assert!(p.iter().all(|&a| (1..=8).contains(&a)));
    assert_eq!(d.len(), p.len());
    assert_eq!(x.len(), p.len());
    assert!(x.len().is_multiple_of(width));
    (0..x.len())
        .step_by(width)
        .map(|k| {
            let mut loss = Vec::new();
            let mut prior = Vec::new();
            let mut forward = Vec::new();
            for i in k..k + width {
                let a = u64::from(d[i]);
                let b = u64::from(x[i]);
                let l = if MATCH {
                    (a as i64 - b as i64).unsigned_abs()
                } else if b > a {
                    b
                } else {
                    a
                };
                loss.push(l);
                prior.push(u64::from(p[i]));
                forward.push(u64::from(p[i]) * 2_u64.pow((15 - l) as u32));
            }
            let mode = |arr: &[u64]| {
                let high = arr.iter().max().unwrap();
                arr.iter().position(|y| y == high).unwrap()
            };
            let min = loss.iter().min().unwrap();
            let winner = loss.iter().position(|c| c == min).unwrap();
            let expected =
                |weights: &[u64]| weights.iter().zip(&loss).map(|(u, v)| u * v).sum::<u64>();
            let f = mode(&forward);
            Three {
                best: ((15 - min) * 512 + 511 - winner as u64) as u16,
                prior_loss: expected(&prior) as u16,
                prior_mass: prior.iter().sum::<u64>() as u16,
                prior_mode: mode(&prior) as u16,
                forward_loss: expected(&forward) as u32,
                forward_mass: forward.iter().sum::<u64>() as u32,
                forward_mode: (forward[f] * 512 + 511 - f as u64) as u32,
            }
        })
        .collect()
}
