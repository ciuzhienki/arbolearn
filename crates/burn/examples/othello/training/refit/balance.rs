//! Preserve the mix of outcomes after adding solved root values.
//! The decision filter excludes every forced loss at the root. Even a small weight can change the prior learned by the value head.

use super::*;
use arbolearn::alloc::{Waterfill, deficits, track};

pub(super) fn strength(arg: &str) -> Result<f64> {
    let amount = arg.parse::<f64>()?;
    if !(0.0..=1.).contains(&amount) {
        return Err("root value balance must be between zero and one".into());
    }
    Ok(amount)
}

fn class(x: f64) -> Result<usize> {
    [-1., 0., 1.]
        .iter()
        .position(|&v| x == v)
        .ok_or_else(|| "root value balancing requires solved loss, draw or win labels".into())
}

// V and R are the original value and root histograms. At full strength solve (1-w) V' + w R = V. A negative component cannot be fixed by resampling. Reject it rather than silently changing the requested mix.
fn quotas(v: [u32; 3], r: [f64; 3], w: f64, amount: f64) -> Result<[u32; 3]> {
    let count = |group: [u32; 3]| group.into_iter().map(u64::from).sum::<u64>();
    let total = u32::try_from(count(v))?;
    if total == 0
        || r.iter().any(|&m| !m.is_finite() || m < 0.)
        || (r.iter().sum::<f64>() - f64::from(total)).abs() > 1e-8 * f64::from(total)
        || !(w > 0. && w < 1. && (0.0..=1.).contains(&amount))
    {
        return Err("invalid balance inputs".into());
    }
    let mut target = [0.; 3];
    for ((mass, a), b) in target.iter_mut().zip(v).zip(r) {
        let x = f64::from(a);
        let desired = x + amount * w / (1. - w) * (x - b);
        // The trainer receives a float32 weight. At an exact zero quota its rounding alone can make a feasible count negative.
        // Bound the effect on the numerator and never forgive half a row.
        let scale = (1. - amount) * x + amount * b;
        let slack = (scale * w * f64::from(f32::EPSILON) / (1. - w)).min(0.5);
        if desired < -slack {
            return Err("cannot match outcome mix, reduce root weight or balance".into());
        }
        *mass = desired.max(0.) / f64::from(total);
    }
    // Give whole training rows to the largest remaining deficits using the same integer allocation as a packet of search visits.
    let mut deficit = Vec::new();
    let mut allocation = [0; 3];
    deficits(&target, &allocation, total, &mut deficit);
    track(&mut Waterfill::new(), &deficit, total, &mut allocation);
    Ok(allocation)
}

// Change the minimum number of slots. Only repeat a sample after every recorded exposure in its class has had a turn. Keep the policy stream and the ordering of all retained value rows intact.
fn replace(
    rows: &mut [[usize; BATCH]],
    mut groups: [Vec<usize>; 3],
    desired: [u32; 3],
    rng: &mut Rng,
) -> Result<usize> {
    let mut slots = Vec::new();
    let mut replacements = Vec::new();
    let original = rows.as_flattened();
    for (indices, count) in groups.iter_mut().zip(desired) {
        let goal = count as usize;
        if goal == indices.len() {
            continue;
        }
        rng.shuffle(indices);
        if goal < indices.len() {
            slots.extend_from_slice(indices.split_at(goal).1);
        } else {
            if indices.is_empty() {
                return Err("missing value class".into());
            }
            for &index in indices.iter().cycle().take(goal - indices.len()) {
                replacements.push(*original.get(index).ok_or("invalid value index")?);
            }
        }
    }
    if slots.len() != replacements.len() {
        return Err("inconsistent class quotas".into());
    }
    rng.shuffle(&mut slots);
    let changed = slots.len();
    let out = rows.as_flattened_mut();
    for (index, id) in slots.into_iter().zip(replacements) {
        *out.get_mut(index).ok_or("invalid value slot")? = id;
    }
    Ok(changed)
}

fn mass(case: &Case, target: PolicyLabel) -> Result<[f64; 3]> {
    let mut bins = [0.; 3];
    for (action, p) in target.targets(case)?.policy {
        let (_, x) = case
            .outcomes
            .iter()
            .find(|&&(a, _)| a == action)
            .ok_or("missing solved outcome")?;
        let slot = class(f64::from(*x))?;
        *bins.get_mut(slot).ok_or("missing root class")? += p;
    }
    Ok(bins)
}

impl Inputs {
    pub(super) fn balance(&mut self, weight: f64, amount: f64, target: PolicyLabel) -> Result<()> {
        let schedule = &mut self.schedule;
        let mut groups: [Vec<usize>; 3] = Default::default();
        let n = u32::try_from(schedule.value.as_flattened().len())?;
        // The squared loss at an expectation and the expected squared loss differ by a constant independent of the network. Count each outcome with its policy mass, including fractional draws.
        let histograms = self
            .record
            .training
            .iter()
            .map(|case| mass(case, target))
            .collect::<Result<Vec<_>>>()?;
        let mut roots = [0.; 3];
        for &id in schedule.policy.as_flattened() {
            let mass = histograms.get(id).ok_or("missing policy row")?;
            for (total, p) in roots.iter_mut().zip(mass) {
                *total += p;
            }
        }
        for (index, &id) in schedule.value.as_flattened().iter().enumerate() {
            let (state, value) = schedule.examples.get(id).ok_or("missing value row")?;
            let label = class(value.of(state.to_move()))?;
            groups
                .get_mut(label)
                .ok_or("missing child class")?
                .push(index);
        }
        let before = groups.each_ref().map(|v| v.len() as u32);
        let after = quotas(before, roots, weight, amount)?;
        let mut rng = Rng::new(schedule.shuffle_seed.unwrap_or(SEED)).fork();
        let mut rows = schedule.value.clone();
        let changed = replace(&mut rows, groups, after, &mut rng)?;
        if changed != 0 {
            schedule.replace_value_rows(rows)?;
        }
        eprintln!(
            "root_balance={amount} changed={changed}/{n} roots={roots:?} original={before:?} resampled={after:?}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_the_weighted_mix_and_reject_impossible_replacements() -> Result<()> {
        let w = f64::from(0.2_f32);
        assert_eq!(quotas([1, 15, 16], [5., 11., 16.], w, 1.)?, [0, 16, 16]);
        assert!(quotas([1, 15, 16], [5.001, 10.999, 16.], w, 1.).is_err());
        assert_eq!(quotas([1, 15, 16], [3., 12.5, 16.5], w, 1.)?, [0, 16, 16]);
        let v = [33, 12, 51];
        let r = [0., 12., 84.];
        assert_eq!(quotas(v, r, 0.25, 1.)?, [44, 12, 40]);
        assert_eq!(quotas(v, r, 0.25, 0.)?, v);
        assert_eq!(quotas(v, r, 0.25, 0.25)?, [36, 12, 48]);
        assert!(quotas(v, r, 0.75, 1.).is_err());
        assert!(quotas(v, [0., 0., 1.], 0.25, 1.).is_err());
        assert!(quotas([0; 3], [0.; 3], 0.25, 1.).is_err());
        for bad in ["NaN", "inf", "-0.1", "1.1"] {
            assert!(strength(bad).is_err());
        }
        assert!(class(0.99).is_err());
        Ok(())
    }

    #[test]
    fn replacement_preserves_slots_outside_the_surplus_class() -> Result<()> {
        let original: Vec<_> = (0..3)
            .map(|i| std::array::from_fn(|j| i * BATCH + j))
            .collect();
        let groups = [(0..33).collect(), (33..45).collect(), (45..96).collect()];
        let mut a = original.clone();
        let mut b = original.clone();
        for data in [&mut a, &mut b] {
            assert_eq!(
                replace(data, groups.clone(), [44, 12, 40], &mut Rng::new(71))?,
                11
            );
            let mut added = Vec::new();
            for (&x, &y) in data.as_flattened().iter().zip(original.as_flattened()) {
                if x != y {
                    assert!(y >= 45 && x < 33);
                    added.push(x);
                }
            }
            added.sort_unstable();
            added.dedup();
            assert_eq!(added.len(), 11);
        }
        assert_eq!(a, b);
        Ok(())
    }
}
