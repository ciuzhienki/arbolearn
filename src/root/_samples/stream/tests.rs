use super::super::Samples;
use super::*;
use crate::utility::{GeneralSum, ZeroSum};

#[test]
fn shard_boundaries_and_order_cannot_change_a_tie() -> Result<(), Error> {
    let tiny = f64::from_bits(1);
    let m = f64::MAX;
    let observations = [
        GeneralSum([m, -m, -tiny]),
        GeneralSum([m, m, 0.]),
        GeneralSum([-m, -m, 0.]),
        GeneralSum([-m, m, 0.]),
        GeneralSum([1., tiny, 0.]),
    ];
    let expected = Branch::from_returns(2, &observations)?;
    for at in 0..=observations.len() {
        let (a, b) = observations.split_at(at);
        let mut left = BranchSamples::new();
        let mut right = BranchSamples::default();
        for &x in a {
            left.observe(x)?;
        }
        for &x in b.iter().rev() {
            right.observe(x)?;
        }
        let mut split = right.clone();
        split.merge(&left)?;
        left.merge(&right)?;
        for stats in [left, split] {
            let result = stats.branch(2)?;
            assert_eq!(result, expected);
            assert_eq!(result.value.of(2).to_bits(), (-0.0_f64).to_bits());
        }
    }
    Ok(())
}

#[test]
fn repeated_visits_and_carries_preserve_every_bit() -> Result<(), Error> {
    let max = u64::MAX;
    let n = max / 2;
    for x in [f64::MAX, 1., f64::MIN_POSITIVE, f64::from_bits(1)] {
        let mut left = BranchSamples::new();
        let mut right = BranchSamples::new();
        left.observe_n(ZeroSum(x), n)?;
        right.observe_n(ZeroSum(x), max - n)?;
        let mut positive = left.clone();
        positive.merge(&right)?;
        assert_eq!(positive.visits(), max);
        assert_eq!(positive.branch(0)?.value, ZeroSum(x));
        assert_eq!(positive.merge(&left), Err(Error::Dimensions));
        assert_eq!(positive.observe(ZeroSum(0.)), Err(Error::Dimensions));
        assert_eq!(positive.branch(0)?.value, ZeroSum(x));
        assert_eq!(positive.visits(), max);
        left.observe_n(ZeroSum(-x), n)?;
        left.observe(ZeroSum(1.))?;
        assert_eq!(left.branch(())?.value, ZeroSum(2.0_f64.powi(-64)));
    }
    Ok(())
}

#[test]
fn invalid_coordinates_are_atomic_and_zero_multiplicity_is_ignored() -> Result<(), Error> {
    let mut stats = BranchSamples::new();
    let bad = GeneralSum([f64::MAX, f64::NAN]);
    stats.observe_n(bad, 0)?;
    assert_eq!(stats.branch(()), Err(Error::NoVisits));
    let good = GeneralSum([2., -3.]);
    stats.observe(good)?;
    assert_eq!(stats.observe_n(bad, 2), Err(Error::NonFinite));
    assert_eq!(stats.visits(), 1);
    assert_eq!(stats.branch(())?.value, good);
    Ok(())
}

#[test]
fn only_the_coordinate_requiring_a_third_word_promotes() -> Result<(), Error> {
    let mut stats = BranchSamples::new();
    let big = 2f64.powi(54);
    let tiny = 2f64.powi(-54);
    for x in [[1., big, big], [1., 1., 1.], [1., 0., tiny]] {
        stats.observe(GeneralSum(x))?;
    }
    assert!(matches!(
        stats.sums.as_slice(),
        [
            SampleTotal::Repeated(_),
            SampleTotal::Sum(_),
            SampleTotal::Exact(_)
        ]
    ));
    let mut end = BranchSamples::new();
    end.observe(GeneralSum([1., -big, -big]))?;
    end.observe(GeneralSum([1., 0., -1.]))?;
    stats.merge(&end)?;
    assert_eq!(stats.branch(())?.value, GeneralSum([1., 0.2, tiny / 5.]));
    Ok(())
}

fn check_shards(rows: &[(f64, u64)]) -> Result<(), Error> {
    let mut expected = Samples::new();
    let mut combined = BranchSamples::new();
    for &(value, count) in rows {
        expected.add_counted(value, count);
        combined.observe_n(value, count)?;
        let mean = expected.clone().finish(u128::from(combined.visits()));
        assert_eq!(combined.branch(())?.value.to_bits(), mean.to_bits());
    }
    let expected = expected.finish(u128::from(combined.visits())).to_bits();
    let shard = |part: &[(f64, u64)]| -> Result<_, Error> {
        let mut sum = BranchSamples::new();
        for &(value, n) in part {
            sum.observe_n(value, n)?;
        }
        Ok(sum)
    };
    for split in 0..=rows.len() {
        let (a, b) = rows.split_at(split);
        let mut left = shard(a)?;
        let mut right = shard(b)?;
        let saved = left.clone();
        left.merge(&right)?;
        right.merge(&saved)?;
        for group in [left, right] {
            assert_eq!(group.visits(), combined.visits());
            assert_eq!(group.branch(())?.value.to_bits(), expected);
        }
    }
    Ok(())
}

#[test]
fn counted_prefixes_and_all_splits_match_integer_accumulation() -> Result<(), Error> {
    let limit = 1_u64 << 53;
    for n in [3, limit - 1, limit, limit + 1, u64::MAX - 7] {
        check_shards(&[(0.1, n), (-0.3, 1), (1., 3), (-1., 3)])?;
    }
    let half = u64::MAX / 2;
    check_shards(&[(f64::MAX, half), (-f64::MAX, half), (1., 1)])?;
    check_shards(&[(1., 1), (1., 1), (0., 1)])?;
    let mut rng = crate::rng::Rng::new(8451);
    for range in [1, 52, 2047] {
        for _ in 0..32 {
            let rows: [_; 8] = std::array::from_fn(|_| {
                let exponent = rng.next_u64() % range;
                let bits = (rng.next_u64() & 0x800f_ffff_ffff_ffff) | (exponent << 52);
                (f64::from_bits(bits), 1 + rng.next_u64() % 31)
            });
            check_shards(&rows)?;
        }
    }
    Ok(())
}
