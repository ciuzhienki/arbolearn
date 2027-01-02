//! Evaluate the existing pooled replay over actions with evidence.

use super::selector::{self, N, Replay};

type Checked<T> = Result<T, &'static str>;

pub(super) struct Evidence {
    pub(super) table: Replay,
    counts: Vec<Vec<u32>>,
}

pub(super) struct Decision {
    pub(super) values: Vec<f64>,
    pub(super) pooled: usize,
    pub(super) repeated: usize,
    pub(super) allowed: [bool; N],
}

impl Evidence {
    pub(super) fn new(menus: &[Vec<usize>]) -> Checked<Self> {
        Ok(Self {
            table: Replay::new(menus)?,
            counts: menus.iter().map(|m| vec![0; m.len()]).collect(),
        })
    }

    pub(super) fn add(&mut self, sample: (usize, usize, usize, f32, f32)) -> Checked<()> {
        let (s, a, next, _, discount) = sample;
        let row = self.counts.get(next).ok_or("invalid successor")?;
        if row.is_empty() && discount != 0. {
            return Err("nonzero terminal continuation");
        }
        let count = self
            .counts
            .get_mut(s)
            .and_then(|row| row.get_mut(a))
            .ok_or("missing slot")?;
        self.table.add(0, sample)?;
        *count += 1;
        Ok(())
    }

    pub(super) fn count_bytes(&self) -> usize {
        size_of_val(&self.counts)
            + self.counts.capacity() * size_of::<Vec<u32>>()
            + self
                .counts
                .iter()
                .map(|row| row.capacity() * size_of::<u32>())
                .sum::<usize>()
    }

    pub(super) fn check(&self, steps: usize) -> Checked<()> {
        for row in &self.counts {
            if !row.is_empty() && row.iter().map(|&n| n as usize).sum::<usize>() != steps {
                return Err("wrong number of observations");
            }
        }
        Ok(())
    }

    pub(super) fn supported(&self, menus: &[Vec<usize>], minimum: u32) -> Checked<Vec<Vec<usize>>> {
        if menus.len() != self.counts.len() {
            return Err("wrong state count");
        }
        self.counts
            .iter()
            .zip(menus)
            .map(|(row, legal)| {
                let available: Vec<_> = legal
                    .iter()
                    .copied()
                    .filter(|&a| row.get(a).is_some_and(|&n| n >= minimum))
                    .collect();
                if available.is_empty() && !row.is_empty() {
                    return Err("no supported action");
                }
                Ok(available)
            })
            .collect()
    }

    pub(super) fn policies(
        &self,
        menus: &[Vec<usize>],
        forecasts: &[Vec<u32>],
    ) -> Checked<Vec<Vec<usize>>> {
        let available = self.supported(menus, 1)?;
        let mask: Vec<_> = self
            .counts
            .iter()
            .zip(menus)
            .flat_map(|(row, legal)| {
                legal
                    .iter()
                    .map(move |&a| row.get(a).is_some_and(|&n| n > 0))
            })
            .collect();
        forecasts
            .iter()
            .map(|bits| {
                if bits.len() != mask.len() || bits.iter().any(|&v| !f32::from_bits(v).is_finite())
                {
                    return Err("invalid scores");
                }
                let values: Vec<_> = bits
                    .iter()
                    .zip(&mask)
                    .filter_map(|(&v, &keep)| keep.then_some(v))
                    .collect();
                selector::greedy(&available, &values)
            })
            .collect()
    }

    pub(super) fn decide(&self, policy: &[Vec<usize>], anchor: usize) -> Checked<Decision> {
        let values = self.table.evaluate(policy, 0..2)?;
        let pooled = selector::choose(anchor, &[&values])?;
        let mut filtered = values.clone();
        let mut allowed = [false; N];
        let reference = policy.get(anchor).ok_or("no anchor policy")?;
        let base = *values.get(anchor).ok_or("no anchor return")?;
        for ((actions, eligible), score) in policy.iter().zip(&mut allowed).zip(&mut filtered) {
            *eligible = actions
                .iter()
                .zip(reference)
                .zip(&self.counts)
                .all(|((&a, &b), row)| {
                    let repeated = |i| row.get(i).is_some_and(|&n| n >= 2);
                    a == b || (repeated(a) && repeated(b))
                });
            if !*eligible {
                *score = base;
            }
        }
        let repeated = selector::choose(anchor, &[&filtered])?;
        Ok(Decision {
            values,
            pooled,
            repeated,
            allowed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rare_actions_can_enter_only_the_pooled_choice() -> Checked<()> {
        let menus = [vec![2, 0, 1], vec![]];
        let mut data = Evidence::new(&menus)?;
        data.add((0, 0, 1, 0., 0.))?;
        data.add((0, 0, 1, 0., 0.))?;
        data.add((0, 1, 1, 1., 0.))?;
        data.check(3)?;
        assert!(data.check(4).is_err());
        assert!(data.add((0, 1, 1, 1., 0.5)).is_err());
        let mut q = vec![vec![10f32.to_bits(), 0, 0]; N];
        q[1][2] = 1f32.to_bits();
        let policies = data.policies(&menus, &q)?;
        assert_eq!(policies[0], [0, 0]);
        let result = data.decide(&policies, 0)?;
        assert_eq!((result.pooled, result.repeated), (1, 0));
        assert!(!result.allowed[1]);
        assert_eq!(result.values[1], 1.);
        assert!(!data.decide(&policies, 1)?.allowed[0]);
        data.add((0, 1, 1, 0.5, 0.))?;
        assert_eq!(data.decide(&policies, 0)?.repeated, 1);
        assert_eq!(data.supported(&menus, 2)?, [vec![0, 1], vec![]]);
        assert!(data.count_bytes() > 0);
        Ok(())
    }
}
