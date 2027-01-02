//! Allocate pulls using only completed rewards in the shared arm order.

use std::cmp::Ordering;

#[derive(Default)]
pub struct Trace {
    pub counts: [u32; 9],
    sums: [i32; 9],
    pub samples: [Vec<u8>; 9],
    pub plies: u32,
}

type Draw<'a> = dyn FnMut(usize, u32) -> (i32, u32) + 'a;

impl Trace {
    fn pull(&mut self, i: usize, draw: &mut Draw<'_>) {
        let (payoff, moves) = draw(i, self.counts[i]);
        assert!((-1..=1).contains(&payoff) && (1..=20).contains(&moves));
        self.samples[i].push(b'A' + (3 * (moves - 1) + (payoff + 1) as u32) as u8);
        self.counts[i] += 1;
        self.sums[i] += payoff;
        self.plies += moves;
    }

    fn rank(&self, a: usize, b: usize) -> Ordering {
        (self.sums[b] * self.counts[a] as i32)
            .cmp(&(self.sums[a] * self.counts[b] as i32))
            .then(a.cmp(&b))
    }

    fn leader(&self, k: usize) -> usize {
        (0..k).min_by(|&a, &b| self.rank(a, b)).unwrap()
    }

    fn challenger(&self, leader: usize, k: usize, eighths: i64) -> usize {
        // Square the transportation cost and drop the common factor 1/64.
        let n = i64::from(self.counts[leader]);
        let cost = |j: usize| {
            let m = i64::from(self.counts[j]);
            let gap = i64::from(self.sums[leader]) * m - i64::from(self.sums[j]) * n;
            let total = 8 * gap + eighths * n * m;
            (i128::from(total).pow(2), i128::from(n * m * (n + m)))
        };
        (0..k)
            .filter(|&j| j != leader)
            .min_by(|&a, &b| {
                let (u, v) = cost(a);
                let (x, y) = cost(b);
                (u * y).cmp(&(x * v)).then(a.cmp(&b))
            })
            .unwrap()
    }

    fn index(&self, total: u32, k: usize, c: f64) -> usize {
        let log = f64::from(total).ln();
        let score = |i: usize| {
            let n = f64::from(self.counts[i]);
            f64::from(self.sums[i]) / n + c * (log / n).sqrt()
        };
        (0..k)
            .min_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)))
            .unwrap()
    }

    fn halve(&mut self, mut left: u32, k: usize, draw: &mut Draw<'_>) -> usize {
        let mut active: Vec<_> = (0..k).collect();
        while active.len() > 1 {
            let size = active.len() as u32;
            let rounds = (size - 1).ilog2() + 1;
            let pulls = size.max(left / rounds);
            active.sort_unstable();
            for (j, &i) in active.iter().enumerate() {
                for _ in 0..pulls / size + u32::from((j as u32) < pulls % size) {
                    self.pull(i, draw);
                }
            }
            left -= pulls;
            active.sort_unstable_by(|&a, &b| self.rank(a, b));
            active.truncate(active.len().div_ceil(2));
        }
        assert_eq!(left, 0);
        active[0]
    }

    pub fn run(
        &mut self,
        name: &str,
        budget: u32,
        k: usize,
        mut draw: impl FnMut(usize, u32) -> (i32, u32),
    ) -> usize {
        assert!((2..=9).contains(&k) && matches!(budget, 32 | 128));
        if name == "SH" {
            return self.halve(budget, k, &mut draw);
        }
        for arm in 0..k {
            self.pull(arm, &mut draw);
        }
        assert!(matches!(name, "E1" | "E4" | "E16" | "U4" | "U14" | "U28"));
        let amount = name[1..].parse::<i64>().unwrap();
        let mut pairs = [[(0_u32, 0_u32); 9]; 9];
        for t in k as u32..budget {
            let next = match &name[..1] {
                "E" => {
                    let i = self.leader(k);
                    let j = self.challenger(i, k, amount);
                    let (seen, draws) = &mut pairs[i][j];
                    *seen += 1;
                    if 2 * *draws <= *seen {
                        *draws += 1;
                        j
                    } else {
                        i
                    }
                }
                "U" => self.index(t, k, amount as f64 / 10.),
                _ => panic!("unknown sampler"),
            };
            self.pull(next, &mut draw);
        }
        self.leader(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_tracker_follows_the_published_weak_inequality() {
        let mut ledger = Vec::new();
        let selected = Trace::default().run("E4", 32, 2, |i, n| {
            ledger.push((i, n));
            (1, 1)
        });
        assert_eq!(
            &ledger[..6],
            &[(0, 0), (1, 0), (1, 1), (1, 2), (0, 1), (1, 3)]
        );
        assert_eq!(selected, 0);
    }

    #[test]
    fn exact_cost_accounts_for_counts_and_slack() {
        let mut trial = Trace::default();
        trial.counts[..3].copy_from_slice(&[12, 12, 1]);
        trial.sums[..3].copy_from_slice(&[12, 11, 0]);
        assert_eq!(trial.challenger(0, 3, 1), 1);
        assert_eq!(trial.challenger(0, 3, 16), 2);
    }

    #[test]
    fn pulls_have_no_remainders_or_gaps() {
        for name in ["SH", "E1", "E4", "E16", "U4", "U14", "U28"] {
            for size in 2..=9 {
                for budget in [32, 128] {
                    let mut trace = Trace::default();
                    let mut visited = [0; 9];
                    let pick = trace.run(name, budget, size, |i, n| {
                        assert_eq!(n, visited[i]);
                        visited[i] += 1;
                        (if i == size - 1 { 1 } else { -1 }, 8)
                    });
                    assert_eq!(pick, size - 1);
                    assert_eq!(trace.plies, 8 * budget);
                    assert_eq!(trace.counts, visited);
                    assert!(visited[..size].iter().all(|&c| c > 0));
                }
            }
        }
    }
}
