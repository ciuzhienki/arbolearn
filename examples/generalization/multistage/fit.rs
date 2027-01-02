//! A root search for every information set, including zero-reach histories.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Allocation {
    Equal,
    Split,
    Reach,
}

// Each key gets eight trials. Divide the other 24 per key proportionally,
// using the largest remainders and lower indices to settle exact ties.
fn distribute<const N: usize>(weights: [u32; N]) -> [u32; N] {
    let sum: u32 = weights.iter().sum();
    let shares = weights.map(|w| w * 24 * N as u32);
    let mut result = shares.map(|n| 8 + n / sum);
    let left = 32 * N - result.iter().sum::<u32>() as usize;
    let mut order: [usize; N] = array::from_fn(|i| i);
    order.sort_by_key(|&i| (std::cmp::Reverse(shares[i] % sum), i));
    for &i in &order[..left] {
        result[i] += 1;
    }
    result
}

impl Allocation {
    fn opening(self, prior: Prior) -> [u32; 3] {
        let mut visits = [32; 3];
        if self != Self::Equal && prior.tenths != 5 {
            for bit in BITS {
                visits[1 + usize::from(bit)] = if prior.weight(bit) > 5 { 48 } else { 16 };
            }
        }
        visits
    }

    fn closing(self, prior: Prior, first: &[Vote]) -> [u32; 12] {
        let mut visits = [32; 12];
        if self == Self::Reach {
            let public = distribute::<4>(array::from_fn(|i| {
                let cue = i >= 2;
                let mass = BITS.map(|bit| prior.weight(bit) * likelihood(bit, cue));
                (mass[0] + mass[1]) * first[0].weight(i % 2 == 1)
            }));
            let private = distribute::<8>(array::from_fn(|i| {
                let bit = i >= 4;
                let role = 1 + usize::from(bit);
                // Clear both first-report denominators with their product.
                prior.weight(bit)
                    * likelihood(bit, i % 4 >= 2)
                    * first[role].weight(i % 2 == 1)
                    * first[3 - role].visits
            }));
            visits[..4].copy_from_slice(&public);
            visits[4..].copy_from_slice(&private);
        }
        visits
    }
}

struct Search {
    first: [Vote; 3],
    prior: Prior,
    streams: Rng,
    calls: Cell<u32>,
}

impl Search {
    fn run(&mut self, role: usize, history: Option<(bool, bool)>, budget: u32) -> Result<Vote> {
        let seed = self.streams.next_u64();
        let trial = Trial { seed, budget };
        let observer = u8::from(role != 0);
        let signal = (role != 0).then_some(role == 2);
        let positive = self.prior.positive(history.map(|(cue, _)| cue));
        let before = self.calls.get();
        let policy = trial.search(observer, seed, |rng| {
            let bit = signal.unwrap_or_else(|| rng.open01() < positive);
            let stage = history.map_or(Stage::Opening, |(cue, own)| {
                // Opponent moves were never revealed. Redraw one from the
                // frozen first policy conditional on the sampled bit.
                let opposing = if role == 0 { 1 + usize::from(bit) } else { 0 };
                let other = rng.open01() < self.first[opposing].probability(true);
                let pair = if role == 0 {
                    [own, other]
                } else {
                    [other, own]
                };
                Stage::Closing(pair, cue)
            });
            Round {
                bit,
                stage,
                calls: &self.calls,
            }
        })?;
        let (length, keys) = if history.is_none() { (3, 15) } else { (1, 5) };
        if self.calls.get() - before != budget * length || policy.information_sets > keys {
            return Err("invalid information or simulation count".into());
        }
        let mut yes = 0;
        for mv in &policy.policy {
            if (mv.probability - f64::from(mv.visits) / f64::from(budget)).abs() > 1e-12 {
                return Err("non-empirical policy".into());
            }
            if mv.action {
                yes += mv.visits;
            }
        }
        Ok(Vote {
            visits: budget,
            yes,
        })
    }
}

impl Profile {
    pub(super) fn fit(seed: u64, prior: Prior, allocation: Allocation) -> Result<Self> {
        let [_, _, streams] = Trial { seed, budget: 32 }.streams();
        let mut search = Search {
            first: [Vote::default(); 3],
            prior,
            streams,
            calls: Cell::new(0),
        };
        for (role, n) in allocation.opening(prior).into_iter().enumerate() {
            search.first[role] = search.run(role, None, n)?;
        }
        let mut votes = [Vote::default(); 15];
        votes[..3].copy_from_slice(&search.first);
        let remaining = allocation.closing(prior, &search.first);
        for (i, n) in remaining.into_iter().enumerate() {
            let (role, cue, own) = (i / 4, i % 4 >= 2, i % 2 == 1);
            votes[closing(role, cue, own)] = search.run(role, Some((cue, own)), n)?;
        }
        if search.calls.get() != CALLS {
            return Err("unbalanced budget".into());
        }
        Ok(Self(votes))
    }
}

#[test]
fn rounding_preserves_the_floor_and_exact_totals() {
    assert_eq!(distribute([0, 0, 0, 1]), [8, 8, 8, 104]);
    assert_eq!(distribute([1, 1, 1, 6]), [19, 19, 18, 72]);
    assert_eq!(distribute([1; 8]), [32; 8]);
}
