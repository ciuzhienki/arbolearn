//! Order the child value observations independently of the policy batches.

use super::{BATCH, Case, Result, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sampling {
    Roots,
    Children,
    Tree,
    Rounds,
    Stratified,
    Siblings,
}

impl Sampling {
    pub(super) fn parse(name: &str) -> Result<Self> {
        match name {
            "roots" => Ok(Self::Roots),
            "children" => Ok(Self::Children),
            "tree" => Ok(Self::Tree),
            "rounds" => Ok(Self::Rounds),
            "stratified" => Ok(Self::Stratified),
            "siblings" => Ok(Self::Siblings),
            _ => Err("expected roots, children, tree, rounds, stratified or siblings".into()),
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Roots => "roots",
            Self::Children => "children",
            Self::Tree => "tree",
            Self::Rounds => "rounds",
            Self::Stratified => "stratified",
            Self::Siblings => "siblings",
        }
    }
}

pub(super) fn batches(
    size: usize,
    steps: usize,
    parents: Option<&[Case]>,
    rng: &mut Rng,
) -> Result<Vec<[usize; BATCH]>> {
    use arbolearn::rl::training::EpochOrder;

    if size == 0 {
        return Err("empty sample pool".into());
    }
    let mut order = match parents {
        Some(train) => EpochOrder::branches(train.iter().map(|c| c.outcomes.len()))?,
        None => EpochOrder::flat(size)?,
    };
    let mut schedule = Vec::new();
    schedule.try_reserve_exact(steps)?;
    schedule.resize(steps, [0; BATCH]);
    for pass in schedule.as_flattened_mut().chunks_mut(size) {
        let indices = order.shuffle(rng);
        if indices.len() != size {
            return Err("inconsistent sample pool".into());
        }
        pass.copy_from_slice(indices.get(..pass.len()).ok_or("short sample pool")?);
    }
    Ok(schedule)
}

#[test]
fn rounds_visit_every_parent_before_reusing_one_and_cover_the_full_pool() -> Result<()> {
    use super::{Schedule, dataset};
    let cases = dataset(42, 874)?;
    let train = cases.get(..40).ok_or("missing rows")?;
    let random = Schedule::new(&cases, 2, 24, "children")?;
    let rounds = Schedule::new(&cases, 2, 24, "rounds")?;
    assert_eq!(rounds.policy, random.policy);
    assert_eq!(rounds.examples, random.examples);
    let parents = train
        .iter()
        .enumerate()
        .flat_map(|(i, c)| std::iter::repeat_n(i, c.outcomes.len()))
        .collect::<Vec<_>>();
    let all = rounds.value.into_iter().flatten().collect::<Vec<_>>();
    assert!(all.len() > parents.len());
    for sweep in all.chunks_exact(parents.len()) {
        let mut indices = sweep.to_vec();
        indices.sort_unstable();
        assert!(indices.into_iter().eq(0..parents.len()));
        let mut remain = sweep;
        for round in 0.. {
            let expected = train
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (round < c.outcomes.len()).then_some(i))
                .collect::<Vec<_>>();
            if expected.is_empty() {
                break;
            }
            let (group, rest) = remain.split_at(expected.len());
            let mut actual = group
                .iter()
                .filter_map(|&i| parents.get(i).copied())
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(expected, actual);
            remain = rest;
        }
        assert!(remain.is_empty());
    }
    Ok(())
}

// Treat each solved mover outcome as a branch of a chance node. The target frequencies come from the pool itself. Tracking the cumulative deficit avoids losing rare labels to rounding in every minibatch.
pub(super) fn stratified(
    examples: &[(super::Othello, super::ZeroSum)],
    steps: usize,
    rng: &mut Rng,
) -> Result<Vec<[usize; BATCH]>> {
    use arbolearn::{
        alloc::{Waterfill, deficits, track},
        game::Utility,
    };

    let size = u32::try_from(examples.len())?;
    if size == 0 {
        return Err("empty value pool".into());
    }
    let mut groups = [Vec::new(), Vec::new(), Vec::new()];
    for (index, (state, value)) in examples.iter().enumerate() {
        let label = value.of(state.to_move());
        let group = [-1., 0., 1.]
            .iter()
            .position(|&v| v == label)
            .and_then(|slot| groups.get_mut(slot))
            .ok_or("bad value label")?;
        group.push(index);
    }
    let target = groups.each_ref().map(|g| g.len() as f64 / f64::from(size));
    let mut scratch = Waterfill::new();
    let mut deficit = Vec::new();
    let mut schedule = Vec::new();
    schedule.try_reserve_exact(steps)?;
    let mut counts = [0u32; 3];
    let mut remaining = 0;
    for _ in 0..steps {
        let mut batch = [0; BATCH];
        let mut tail = batch.as_mut_slice();
        while !tail.is_empty() {
            if remaining == 0 {
                for group in &mut groups {
                    rng.shuffle(group);
                }
                counts.fill(0);
                remaining = size;
            }
            let k = remaining.min(tail.len() as u32);
            let (packet, rest) = tail.split_at_mut(k as usize);
            tail = rest;
            let before = counts;
            deficits(&target, &counts, k, &mut deficit);
            track(&mut scratch, &deficit, k, &mut counts);
            let mut output = packet.iter_mut();
            for ((group, lo), hi) in groups.iter().zip(before).zip(counts) {
                for &row in group
                    .get(lo as usize..hi as usize)
                    .ok_or("value pool exhausted")?
                {
                    *output.next().ok_or("oversized packet")? = row;
                }
            }
            if output.next().is_some() {
                return Err("incomplete packet".into());
            }
            rng.shuffle(packet);
            remaining -= k;
        }
        schedule.push(batch);
    }
    Ok(schedule)
}

#[test]
fn strata_reproduce_the_empirical_label_mix_without_replacing_children() -> Result<()> {
    use super::{Schedule, dataset};
    use arbolearn::game::Utility;
    let cases = dataset(39, 712)?;
    let base = Schedule::new(&cases, 2, 25, "children")?;
    let s = Schedule::new(&cases, 2, 25, "stratified")?;
    assert_eq!(base.policy, s.policy);
    assert_eq!(base.examples, s.examples);
    let n = s.examples.len();
    let labels = s
        .examples
        .iter()
        .map(|(state, v)| v.of(state.to_move()))
        .collect::<Vec<_>>();
    let mut seen = vec![false; n];
    let mut cursor = 0;
    let mut counts = [0; 3];
    let outcomes = [-1., 0., 1.];
    let expected = outcomes.map(|y| labels.iter().filter(|&&v| v == y).count() as f64 / n as f64);
    for batch in &s.value {
        for &row in batch {
            let flag = seen.get_mut(row).ok_or("bad index")?;
            assert!(!*flag);
            *flag = true;
            let label = labels.get(row).ok_or("missing label")?;
            for (y, count) in outcomes.iter().zip(&mut counts) {
                *count += usize::from(y == label);
            }
            cursor += 1;
            if cursor == n {
                assert!(seen.iter().all(|&v| v));
                seen.fill(false);
                cursor = 0;
                counts.fill(0);
            }
        }
        for (count, fraction) in counts.iter().zip(expected) {
            assert!((*count as f64 - fraction * cursor as f64).abs() < 1.);
        }
    }
    Ok(())
}

// Try to place two contrasting siblings in the same update without duplicating rare outcomes or drawing from a different parent pool.
pub(super) fn siblings(
    train: &[Case],
    size: usize,
    steps: usize,
    rng: &mut Rng,
) -> Result<Vec<[usize; BATCH]>> {
    if size == 0 {
        return Err("empty sibling pool".into());
    }
    let mut schedule = Vec::new();
    schedule.try_reserve_exact(steps)?;
    schedule.resize(steps, [0; BATCH]);
    let mut pairs = Vec::with_capacity(size / 2);
    let mut spare = Vec::with_capacity(train.len());
    let mut children = Vec::new();
    for pass in schedule.as_flattened_mut().chunks_mut(size) {
        pairs.clear();
        spare.clear();
        let mut offset = 0;
        for root in train {
            children.clear();
            children.extend(
                root.outcomes
                    .iter()
                    .enumerate()
                    .map(|(j, &(_, score))| (offset + j, score)),
            );
            offset += children.len();
            rng.shuffle(&mut children);
            children.sort_by_key(|&(_, score)| score);
            let (small, large) = children.split_at(children.len() / 2);
            for (&(i, _), &(j, _)) in small.iter().zip(large.iter().rev()) {
                pairs.push([i, j]);
            }
            if !children.len().is_multiple_of(2)
                && let Some(&(i, _)) = large.first()
            {
                spare.push(i);
            }
        }
        if offset != size {
            return Err("inconsistent sibling pool".into());
        }
        rng.shuffle(&mut spare);
        let (other, last) = spare.as_chunks::<2>();
        pairs.extend_from_slice(other);
        rng.shuffle(&mut pairs);
        for pair in &mut pairs {
            rng.shuffle(pair);
        }
        for (x, &i) in pass.iter_mut().zip(pairs.as_flattened().iter().chain(last)) {
            *x = i
        }
    }
    Ok(schedule)
}

#[test]
fn sibling_draws_pair_the_extremes_and_preserve_the_policy_stream() -> Result<()> {
    use super::{Schedule, dataset};
    let cases = dataset(42, 874)?;
    let plain = Schedule::new(&cases, 2, 24, "children")?;
    let paired = Schedule::new(&cases, 2, 24, "siblings")?;
    assert_eq!(plain.policy, paired.policy);
    assert_eq!(plain.examples, paired.examples);
    let train = cases.get(..40).ok_or("no training roots")?;
    let mut expected = Vec::new();
    let mut source = Vec::new();
    for (k, root) in train.iter().enumerate() {
        let mut scores = Vec::new();
        for &(_, v) in &root.outcomes {
            scores.push(v);
            source.push((k, v));
        }
        scores.sort_unstable();
        expected.extend(
            scores
                .iter()
                .zip(scores.iter().rev())
                .take(scores.len() / 2)
                .map(|(&x, &y)| (k, x, y)),
        );
    }
    let draws = paired.value.as_flattened();
    assert!(draws.len() >= source.len());
    for epoch in draws.chunks_exact(source.len()) {
        let mut indices = epoch.to_vec();
        indices.sort_unstable();
        assert!(indices.into_iter().eq(0..source.len()));
        let mut got = Vec::new();
        for &[i, j] in epoch.as_chunks::<2>().0 {
            let &(a, x) = source.get(i).ok_or("unknown child")?;
            let &(b, y) = source.get(j).ok_or("unknown child")?;
            if a == b {
                got.push((a, x.min(y), x.max(y)));
            }
        }
        got.sort_unstable();
        expected.sort_unstable();
        assert_eq!(got, expected);
    }
    Ok(())
}

#[test]
fn tree_value_pool_covers_every_root_and_branch_with_one_shared_shuffle() -> Result<()> {
    use super::{Schedule, dataset};
    let cases = dataset(42, 874)?;
    let tree = Schedule::new(&cases, 2, 24, "tree")?;
    let children = Schedule::new(&cases, 2, 24, "children")?;
    let roots = Schedule::new(&cases, 2, 24, "roots")?;
    assert_eq!(tree.policy, children.policy);
    let mut all = roots.examples;
    all.extend(children.examples);
    assert_eq!(tree.examples, all);
    let indices = tree.value.as_flattened();
    assert!(indices.len() > all.len());
    for sweep in indices.chunks(all.len()) {
        let mut sorted = sweep.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), sweep.len());
        assert!(sorted.iter().all(|&i| i < all.len()));
    }
    Ok(())
}

#[test]
fn explicit_streams_keep_policy_and_value_prefixes_across_horizons() -> Result<()> {
    use super::{Schedule, dataset};
    let cases = dataset(39, 1791)?;
    let (train, test) = cases.split_at(37);
    for source in [
        "roots",
        "children",
        "tree",
        "rounds",
        "stratified",
        "siblings",
    ] {
        let build = |epochs, seed| Schedule::shuffled(train, test, epochs, source, Some(seed));
        let short = build(13, 29)?;
        let long = build(24, 29)?;
        let other = build(13, 31)?;
        assert!(long.policy.starts_with(&short.policy), "{source}");
        assert!(long.value.starts_with(&short.value), "{source}");
        assert_ne!(other.policy, short.policy);
        assert_ne!(other.value, short.value);
    }
    Ok(())
}
