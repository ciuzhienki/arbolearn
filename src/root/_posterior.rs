//! Plan a batch of sparse posterior queries from visit counts. The implementation lives in `crates/sampling/src/posterior.rs`. Keep the search imports and the random stream stable for callers of this crate.

pub use arbolearn_sampling::{Posterior, VisitSampler};

#[test]
fn posterior_replays_the_same_words_through_the_standalone_interface() {
    use crate::rng::Rng;

    let counts = [u64::MAX, 0, 7, 13, u64::MAX];
    let scores = [1, 6, 2, 3, 8];
    let mut visits: VisitSampler = counts.into_iter().collect();
    let mut table: arbolearn_sampling::VisitSampler = counts.into_iter().collect();
    let mut rng = Rng::new(15);
    let mut reference = rng.clone();
    for draws in [1, 3, 12, 64] {
        let plan: Posterior = visits.posterior(draws, 1..=8, &mut rng).unwrap();
        let mut words = || reference.next_u64();
        let batch = table.posterior(draws, 1..=8, &mut words).unwrap();
        assert_eq!(plan.slots(), batch.slots());
        let replies: Vec<_> = plan.slots().iter().map(|&slot| scores[slot]).collect();
        let results = plan.finish(&replies, &mut rng).unwrap();
        assert_eq!(results.len(), draws);
        assert_eq!(results, batch.finish(&replies, &mut words).unwrap());
        assert_eq!(rng, reference);
        assert_eq!(visits.total(), table.total());
    }
}
