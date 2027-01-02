//! Exact paired records for generated integer priors, plans, and replies.

use arbolearn::rng::Rng;
use arbolearn::root::VisitSampler;

pub fn probes() {
    for seed in 0..256 {
        let mut rng = Rng::new(seed + (1 << 33));
        let size = [2, 9, 31, 256, 1025][seed as usize % 5];
        let (p, lo, hi) = match seed % 8 {
            0 => (vec![1, u64::MAX - 2, 0, 1], 1, u64::MAX),
            1 => (vec![u64::MAX, 0, 1, u64::MAX], 1, 2),
            2 => (vec![1; size], 4, 4),
            3 => (vec![0, 1, 0], 1, u64::MAX),
            x => (
                (0..size).map(|_| rng.next_u64() % 17).collect(),
                1,
                1 << (2 * x),
            ),
        };
        let mut sampler: VisitSampler = p.iter().copied().collect();
        let prior = sampler.clone();
        let k = [1, 2, 4, 16][(seed as usize / 3) % 4];
        let plan = sampler.posterior(k, lo..=hi, &mut rng).unwrap();
        assert_eq!(sampler, prior);
        let slots = plan.slots().to_vec();
        let replies: Vec<_> = slots
            .iter()
            .map(|&i| match (i as u64 + seed) % 3 {
                0 => lo,
                1 => hi,
                _ => lo + (hi - lo) / 2,
            })
            .collect();
        let winners = plan.finish(&replies, &mut rng).unwrap();
        assert!(winners.iter().all(|i| slots.contains(i)));
        println!("{seed} {slots:?} {winners:?} {:?}", rng.state());
    }
}
