//! Compare policies using only sampled transitions and their legal actions.

use std::mem::size_of;

pub(super) const N: usize = 8;
const EPSILON: f64 = 1e-10;
type Checked<T> = Result<T, &'static str>;

// Successor, reward bits, discount bits, and multiplicity. Keep the observation precision.
type Edge = [u32; 4];
type Cell = [Vec<Edge>; 2];

pub(super) struct Replay {
    rows: Vec<Vec<Cell>>,
}

impl Replay {
    pub(super) fn new(menus: &[Vec<usize>]) -> Checked<Self> {
        let mut rows = Vec::with_capacity(menus.len());
        for menu in menus {
            let mut available = menu.clone();
            available.sort_unstable();
            if !available.into_iter().eq(0..menu.len()) {
                return Err("expected a permutation of the physical action slots");
            }
            rows.push(vec![[Vec::new(), Vec::new()]; menu.len()]);
        }
        if rows.iter().all(Vec::is_empty) {
            return Err("empty replay");
        }
        Ok(Self { rows })
    }

    pub(super) fn add(
        &mut self,
        sweep: usize,
        (state, action, next, reward, discount): (usize, usize, usize, f32, f32),
    ) -> Checked<()> {
        if next >= self.rows.len() || !reward.is_finite() || !(0.0..=1.0).contains(&discount) {
            return Err("invalid transition");
        }
        let cell = self
            .rows
            .get_mut(state)
            .and_then(|m| m.get_mut(action))
            .and_then(|entry| entry.get_mut(sweep % 2))
            .ok_or("unknown slot")?;
        let dest = u32::try_from(next).map_err(|_| "large state index")?;
        let (value, weight) = (reward.to_bits(), discount.to_bits());
        if let Some([_, _, _, n]) = cell
            .iter_mut()
            .find(|&&mut [s, r, d, _]| (s, r, d) == (dest, value, weight))
        {
            *n = n.checked_add(1).ok_or("counter overflow")?;
        } else {
            cell.push([dest, value, weight, 1]);
        }
        Ok(())
    }

    pub(super) fn complete(&self, sweeps: usize) -> Checked<()> {
        if sweeps == 0 || !sweeps.is_multiple_of(2) {
            return Err("even number of sweeps required");
        }
        for fold in self.rows.iter().flatten().flatten() {
            let n: usize = fold.iter().map(|[_, _, _, k]| *k as usize).sum();
            if n != sweeps / 2 {
                return Err("incomplete state-action coverage");
            }
        }
        Ok(())
    }

    pub(super) fn cells(&self) -> impl Iterator<Item = &Cell> {
        self.rows.iter().flatten()
    }

    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.rows.capacity() * size_of::<Vec<Cell>>()
            + self
                .rows
                .iter()
                .map(|row| row.capacity() * size_of::<Cell>())
                .sum::<usize>()
            + self
                .cells()
                .flatten()
                .map(|fold| fold.capacity() * size_of::<Edge>())
                .sum::<usize>()
    }

    // A two-fold range pools the samples before computing a value. This need not equal the average of the two estimated policy returns.
    fn score(&self, policy: &[usize], folds: std::ops::Range<usize>) -> Checked<f64> {
        if self.rows.len() != policy.len() {
            return Err("wrong policy length");
        }
        let mut live = Vec::new();
        for (s, (menu, action)) in self.rows.iter().zip(policy).enumerate() {
            if menu.is_empty() {
                continue;
            }
            let row = menu.get(*action).ok_or("unknown action")?;
            let sample = row.get(folds.clone()).ok_or("unknown fold")?;
            let mut edges = Vec::new();
            let mut n = 0.;
            let mut reward = 0.;
            for &[next, r, d, count] in sample.iter().flatten() {
                let count = f64::from(count);
                n += count;
                reward += count * f64::from(f32::from_bits(r));
                edges.push((next as usize, count * f64::from(f32::from_bits(d))));
            }
            if n == 0. {
                return Err("empty policy row");
            }
            live.push((s, n, reward, edges));
        }
        let mut current = vec![0.; policy.len()];
        let mut updated = current.clone();
        for _ in 0..256 {
            for (s, n, reward, edges) in &live {
                let mut value = *reward;
                for (next, weight) in edges {
                    value += weight * current.get(*next).ok_or("unknown next state")?;
                }
                *updated.get_mut(*s).ok_or("unknown state")? = value / n;
            }
            std::mem::swap(&mut current, &mut updated);
        }
        Ok(current.iter().sum::<f64>() / live.len() as f64)
    }

    pub(super) fn plan(&self, menus: &[Vec<usize>]) -> Checked<Vec<usize>> {
        if self.rows.len() != menus.len() {
            return Err("invalid tabular dimensions");
        }
        let mut current = vec![0.; menus.len()];
        let mut updated = current.clone();
        let mut action = vec![0; menus.len()];
        let mut scores = Vec::new();
        for step in 1..=256 {
            for (state, (slots, order)) in self.rows.iter().zip(menus).enumerate() {
                if order.is_empty() {
                    continue;
                }
                scores.clear();
                let mut best = f64::NEG_INFINITY;
                for &slot in order {
                    let row = slots.get(slot).ok_or("unknown physical slot")?;
                    let mut count = 0.;
                    let mut value = 0.;
                    for &[next, r, d, n] in row.iter().flatten() {
                        let future = current.get(next as usize).ok_or("unknown successor")?;
                        value += f64::from(n)
                            * (f64::from(f32::from_bits(r))
                                + f64::from(f32::from_bits(d)) * future);
                        count += f64::from(n);
                    }
                    if count == 0. {
                        return Err("missing empirical action");
                    }
                    scores.push((slot, value / count));
                    best = best.max(value / count);
                }
                *updated.get_mut(state).ok_or("missing state")? = best;
                if step == 256 {
                    let (slot, _) = scores
                        .iter()
                        .find(|(_, v)| best - *v <= EPSILON)
                        .ok_or("no tabular action")?;
                    *action.get_mut(state).ok_or("missing decision")? = *slot;
                }
            }
            std::mem::swap(&mut current, &mut updated);
        }
        Ok(action)
    }

    pub(super) fn evaluate(
        &self,
        policies: &[Vec<usize>],
        folds: std::ops::Range<usize>,
    ) -> Checked<Vec<f64>> {
        if policies.len() != N {
            return Err("missing policy");
        }
        policies
            .iter()
            .map(|p| self.score(p, folds.clone()))
            .collect()
    }
}

pub(super) fn greedy(menus: &[Vec<usize>], predictions: &[u32]) -> Checked<Vec<usize>> {
    let mut raw = predictions.iter();
    let mut actions = Vec::with_capacity(menus.len());
    for menu in menus {
        let mut best = f32::NEG_INFINITY;
        let mut action = 0;
        for &slot in menu {
            let value = f32::from_bits(*raw.next().ok_or("short predictions")?);
            if !value.is_finite() {
                return Err("invalid prediction");
            }
            if value > best {
                best = value;
                action = slot;
            }
        }
        actions.push(action);
    }
    if raw.next().is_some() {
        return Err("long predictions");
    }
    Ok(actions)
}

pub(super) fn choose(anchor: usize, estimates: &[&[f64]]) -> Checked<usize> {
    if estimates.is_empty()
        || estimates
            .iter()
            .any(|scores| scores.len() != N || scores.iter().any(|x| !x.is_finite()))
    {
        return Err("wrong policy estimates");
    }
    let mut gain = [f64::INFINITY; N];
    for scores in estimates {
        let baseline = scores.get(anchor).ok_or("unknown anchor")?;
        for (lower, value) in gain.iter_mut().zip(*scores) {
            *lower = lower.min(value - baseline);
        }
    }
    let best = gain.iter().copied().fold(0., f64::max);
    Ok(gain
        .iter()
        .position(|&x| x > EPSILON && best - x <= EPSILON)
        .unwrap_or(anchor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disagreement_preserves_the_anchor() -> Checked<()> {
        let left = [1., 2., 0., 0., 0., 0., 0., 0.];
        let right = [2., 1., 0., 0., 0., 0., 0., 0.];
        assert_eq!(choose(1, &[&left, &right])?, 1);
        assert_eq!(choose(7, &[&left, &right])?, 0);
        let tiny = [0.9e-10, 1.1e-10, 0., 0., 0., 0., 0., 0.];
        assert_eq!(choose(7, &[&tiny])?, 1);
        assert!(choose(8, &[&left]).is_err());
        Ok(())
    }

    #[test]
    fn pooled_transitions_differ_from_mean_returns() -> Checked<()> {
        let menus = [vec![1, 0], vec![]];
        let mut replay = Replay::new(&menus)?;
        for sweep in 0..2 {
            replay.add(sweep, (0, 0, 1, 1., 0.))?;
        }
        assert!(replay.complete(2).is_err());
        replay.add(0, (0, 1, 0, 1., 0.5))?;
        replay.add(1, (0, 1, 1, 0., 0.))?;
        replay.complete(2)?;
        let selected = greedy(&menus, &[1f32.to_bits(), 1f32.to_bits()])?;
        assert_eq!(selected, [1, 0]);
        let policies = vec![selected; 8];
        for (folds, expected) in [(0..1, 2.), (1..2, 0.), (0..2, 2. / 3.)] {
            for value in replay.evaluate(&policies, folds)? {
                assert!((value - expected).abs() < 1e-12);
            }
        }
        assert_eq!(replay.plan(&menus)?, [0, 0]);
        assert!(replay.bytes() > 0);
        assert_eq!(replay.cells().count(), 2);
        assert!(greedy(&menus, &[u32::MAX, 0]).is_err());
        assert!(Replay::new(&[vec![0, 0]]).is_err());
        Ok(())
    }
}
