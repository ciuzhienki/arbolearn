//! Allocate another independent round to complete tasks using first-round counts only.

pub const GRID: [u64; 7] = [1, 2, 3, 4, 6, 8, 16];

#[derive(Debug, Default, Clone, Copy)]
pub struct Count {
    pub falls: u64,
    pub skills: u64,
}

impl Count {
    pub fn add(self, extra: Self) -> Self {
        Self {
            falls: self.falls + extra.falls,
            skills: self.skills + extra.skills,
        }
    }

    pub fn interrupt(self, t: u64) -> bool {
        self.skills == 0 || self.falls * 64 > self.skills * t
    }

    // Compare fractions exactly. A missing observation has a strict priority over a tie.
    fn priority(self, t: u64) -> (bool, u64, u64) {
        assert!(self.falls <= self.skills && self.skills <= 96 * 18);
        assert!((1..64).contains(&t));
        (
            self.skills > 0,
            (self.falls * 64).abs_diff(self.skills * t).pow(2),
            self.skills * t * (64 - t),
        )
    }
}

pub fn assign(t: u64, observed: &[Count; 6]) -> [u8; 4] {
    let keys = observed.map(|x| x.priority(t));
    let mut order = [0usize, 1, 2, 3, 4, 5];
    order.sort_by(|&a, &b| {
        let (va, na, da) = keys[a];
        let (vb, nb, db) = keys[b];
        (va, na * db).cmp(&(vb, nb * da))
    });
    let mut quota = 0u8;
    let mut stop = 0u8;
    for &i in &order[..3] {
        quota |= 1 << i;
        if keys[i].1 <= keys[i].2 {
            stop |= 1 << i;
        }
    }
    [quota, stop, 7, (1 << stop.count_ones()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(falls: u64) -> Count {
        Count { falls, skills: 16 }
    }

    #[test]
    fn matching_the_cutoff_takes_priority_without_triggering_interruption() {
        assert!(!counts(1).interrupt(4));
        assert!(Count::default().interrupt(4));
        assert_eq!(assign(4, &[counts(1); 6]), [7, 7, 7, 7]);
        let mut x = [counts(8); 6];
        x[4] = counts(1);
        x[5] = Count::default();
        assert_eq!(assign(4, &x), [49, 48, 7, 3]);
        assert_eq!(assign(4, &[counts(0); 6]), [7, 0, 7, 0]);
    }

    #[test]
    fn the_second_round_changes_only_the_final_threshold_decision() {
        let mut a = [counts(16); 6];
        a[5] = counts(0);
        let selected = assign(4, &a);
        assert_eq!(selected, [35, 0, 7, 0]);
        assert!(a[5].add(counts(3)).interrupt(4));
        assert_eq!(assign(4, &a), selected);
    }
}
