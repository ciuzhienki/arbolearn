//! Untimed checks create an independent forest per arm while a reference stays live.

use super::{
    Batch, Payoff, rules,
    words::{Words, equal},
};
use arbolearn::root::{Rule, TreePolicy, TreeRule};
use arbolearn_device::{Columns, Error, cuda::CudaForest};
use std::num::NonZeroU32;

impl Words for Vec<u64> {
    fn emit(&self, out: &mut Vec<u64>) {
        out.extend_from_slice(self);
    }
}

pub fn inspect(
    mut f: CudaForest,
    reference: &mut CudaForest,
    batch: &Batch,
    original: &Columns,
) -> Vec<u64> {
    assert_eq!(f.tree_bytes(), reference.tree_bytes());
    let columns = f.columns().unwrap();
    equal(&columns.words(), &original.words(), "independent trees");
    let mut words = columns.words();
    let expansions = f.expansions();
    assert_eq!(expansions, reference.expansions());
    words.extend(expansions.into_iter().map(u64::from));
    let snapshots = words.len();
    let size = columns.visits.len();
    for player in 0..2 {
        let scores = f.revalue(player, Rule::Visits).unwrap().inspection();
        assert_eq!(scores.len(), 2 * size);
        assert!(
            scores[..size]
                .iter()
                .copied()
                .eq(columns.visits.iter().copied().map(u64::from))
        );
        for (&count, &bits) in columns.visits.iter().zip(&scores[size..]) {
            if count == 0 {
                assert_eq!(bits, f64::NEG_INFINITY.to_bits());
            } else {
                assert!(f64::from_bits(bits).is_finite());
            }
        }
        words.extend(scores);
    }
    let raw = f.revalue_many::<Payoff, 3>(rules(), &batch.priors).unwrap();
    assert_eq!(raw.len(), columns.action.len());
    for (r, root) in raw.iter().enumerate() {
        for branch in &root.branches {
            let slot = r * columns.actions + branch.action;
            assert_eq!(branch.visits, u64::from(columns.visits[slot]));
            for player in 0..2 {
                let offset = snapshots + (2 * player + 1) * size + slot;
                assert_eq!(words[offset], branch.values[2].0[player].to_bits());
            }
        }
    }
    raw.emit(&mut words);
    let slots: Vec<_> = columns
        .visits
        .chunks_exact(columns.actions)
        .map(|row| row.iter().rposition(|&count| count > 0))
        .collect();
    let policy = TreePolicy::new(TreeRule::empirical(NonZeroU32::MIN), Rule::Visits);
    f.tree_estimates::<Payoff>(policy, &slots)
        .unwrap()
        .emit(&mut words);
    f.targets(Rule::GREEDY, Rule::Visits)
        .unwrap()
        .emit(&mut words);
    equal(
        &reference.columns().unwrap().words(),
        &original.words(),
        "reference alias",
    );
    equal(
        &f.columns().unwrap().words(),
        &original.words(),
        "changed roots",
    );
    words
}

pub fn recover(mut f: CudaForest, row: usize) -> Vec<u64> {
    let c = f.columns().unwrap();
    let mut invalid = vec![None; c.action.len()];
    let moved = &c.visits[row * c.actions..][..c.actions];
    assert_eq!(moved.iter().copied().sum::<u32>(), 1);
    invalid[row] = Some(moved.iter().position(|&v| v == 0).unwrap());
    let policy = TreePolicy::new(Rule::Visits, Rule::GREEDY);
    let mut words = f.targets(policy.interior, policy.root).unwrap().words();
    assert_eq!(
        f.tree_estimates::<Payoff>(policy, &invalid).err(),
        Some(Error::Root { row })
    );
    assert_eq!(
        f.targets(Rule::Visits, Rule::Elite(2)).err(),
        Some(Error::Config)
    );
    let after = f.targets(policy.interior, policy.root).unwrap().words();
    equal(&words, &after, "read after failure");
    equal(&c.words(), &f.columns().unwrap().words(), "recovery");
    words.extend([row as u64, invalid[row].unwrap() as u64]);
    words
}
