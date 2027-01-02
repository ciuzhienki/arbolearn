//! One bounded scalar from four original lists. No new draws or replies.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Anchor,
    Paired,
    Cyclic,
}

fn held(bits: &[u64], i: usize) -> bool {
    bits[i / 64] & (1 << (i % 64)) != 0
}

fn remove(bits: &mut [u64], i: usize) {
    bits[i / 64] &= !(1 << (i % 64));
}

// A mask holds labels missing from the pilot. Only a first occurrence changes it.
fn groups(method: Method, lists: &[Vec<usize>], d: usize, mut emit: impl FnMut(&[u64], f64)) {
    let mut bits = vec![!0; d.div_ceil(64)];
    if method == Method::Cyclic {
        let n: usize = lists.iter().map(Vec::len).sum();
        let mut first = Vec::with_capacity(d);
        for (j, &i) in lists.iter().flatten().enumerate() {
            if held(&bits, i) {
                first.push((i, n + j));
                remove(&mut bits, i);
            }
        }
        // Moving the pilot start back moves just one first occurrence to the front.
        for (j, &label) in lists.iter().flatten().rev().enumerate() {
            let start = n - 1 - j;
            let at = first.iter().position(|x| x.0 == label).unwrap();
            first.copy_within(..at, 1);
            first[0] = (label, start);
            bits.fill(!0);
            let mut begin = 3;
            for &(i, pos) in &first {
                let end = pos - start + 1;
                if begin < end {
                    emit(&bits, weight(begin, end));
                    begin = end;
                }
                remove(&mut bits, i);
            }
            if begin < n {
                emit(&bits, weight(begin, n));
            }
        }
        return;
    }
    let span = if method == Method::Anchor { 1 } else { 2 };
    for start in (0..4).step_by(span) {
        let end = start + span;
        for rev in [false, true] {
            bits.fill(!0);
            for &i in lists[..start].iter().chain(&lists[end..]).flatten() {
                remove(&mut bits, i);
            }
            if span == 1 {
                emit(&bits, 1.);
                break;
            }
            let len = lists[start].len() + lists[start + 1].len();
            let scale = 1. / (len - 1) as f64;
            let mut order = lists[start..end].iter().flatten();
            let mut begin = 1;
            for j in 1..len {
                let &i = if rev { order.next_back() } else { order.next() }.unwrap();
                if held(&bits, i) {
                    if begin < j {
                        emit(&bits, (j - begin) as f64 * scale);
                    }
                    remove(&mut bits, i);
                    begin = j;
                }
            }
            emit(&bits, (len - begin) as f64 * scale);
        }
    }
}

// Six times the sum of C(k-1,2) over begin <= k < end, factored to avoid cancellation.
fn weight(begin: usize, end: usize) -> f64 {
    let x = (begin - 2) as f64;
    let y = (end - 2) as f64;
    (end - begin) as f64 * (x * x + x * y + y * y - 1.)
}

#[derive(Clone, Copy, Default)]
struct Mean {
    mass: f64,
    sum: f64,
}

impl Mean {
    fn add(&mut self, weight: f64, score: f64) {
        self.mass += weight;
        self.sum += weight * score;
    }

    fn value(self) -> f64 {
        self.sum / self.mass
    }
}

#[derive(Clone, Copy, Default)]
struct State {
    probability: f64,
    released: Mean,
}

// In a uniform permutation the first success is uniform over the successful tickets.
fn append(dp: &mut Vec<State>, r: f64, t: f64, score: f64) {
    dp.push(State::default());
    for k in (1..dp.len()).rev() {
        let prev = dp[k - 1];
        let slot = &mut dp[k];
        slot.probability = r * slot.probability + t * prev.probability;
        slot.released.mass = r * slot.released.mass + t * (prev.released.mass + prev.probability);
        slot.released.sum =
            r * slot.released.sum + t * (prev.released.sum + prev.probability * score);
    }
    dp[0].probability *= r;
}

fn product(p: u64, m: u64) -> u128 {
    u128::from(p) * u128::from(m)
}

struct Paid {
    prior: u64,
    weight: u128,
    mass: f64,
    multiplier: u64,
    score: f64,
    copies: usize,
    ratio: f64,
    gap: f64,
    retain: f64,
    release: f64,
}

struct Packet {
    total: u64,
    low: u64,
    high: u64,
    paid: Vec<Paid>,
}

impl Packet {
    fn backup(&self, mask: &[u64], dp: &mut Vec<State>) -> f64 {
        let mut a = 0;
        let mut b = 0;
        let mut known = Mean::default();
        let mut first = None;
        let mut equal = true;
        for (i, x) in self.paid.iter().enumerate() {
            if held(mask, i) {
                equal &= *first.get_or_insert(x.multiplier) == x.multiplier;
            } else {
                b += x.prior;
                a += x.weight;
                known.add(x.mass, x.score);
            }
        }
        let pilot = known.value();
        if first.is_none() {
            return pilot;
        }
        let lower = product(b, self.low);
        let extra = (a - lower) as f64;
        let upper = product(self.total - b, self.high);
        let g = (upper + lower) as f64;
        let norm = (upper + a) as f64;
        let base = extra / norm;
        let keep = g / norm;
        let mut last = Mean::default();
        if !equal {
            dp.clear();
            dp.push(State {
                probability: 1.,
                ..State::default()
            });
        }
        for (i, x) in self.paid.iter().enumerate() {
            if !held(mask, i) {
                continue;
            }
            let mut mix = Mean::default();
            mix.add(g * x.ratio, x.score);
            mix.add(extra + lower as f64 * x.gap, pilot);
            let value = mix.value();
            last.add(x.copies as f64, value);
            if !equal {
                let r = keep * x.retain;
                let t = base + keep * x.release;
                for _ in 0..x.copies {
                    append(dp, r, t, value);
                }
            }
        }
        if equal {
            return last.value();
        }
        // All failures leave the last ticket, uniform over every occurrence.
        let mut out = Mean::default();
        out.add(dp[0].probability, last.value());
        for (k, state) in dp.iter().enumerate().skip(1) {
            out.mass += state.released.mass / k as f64;
            out.sum += state.released.sum / k as f64;
        }
        out.value()
    }
}

fn merge(groups: &mut Vec<(u64, f64)>, consume: &mut impl FnMut(&[u64], f64)) {
    groups.sort_unstable_by_key(|g| g.0);
    for run in groups.chunk_by(|a, b| a.0 == b.0) {
        consume(&[run[0].0], run.iter().map(|x| x.1).sum());
    }
    groups.clear();
}

/// Supply four validated nonempty lists indexing exactly the paid slots, positive priors and their full total including unpaid slots. Require 0 < low <= multiplier <= high, low < high and scores in [-1,1].
#[allow(clippy::too_many_arguments)]
pub fn estimate(
    method: Method,
    total: u64,
    prior: &[u64],
    low: u64,
    high: u64,
    multiplier: &[u64],
    score: &[f64],
    lists: &[Vec<usize>],
) -> f64 {
    assert_eq!(lists.len(), 4);
    let d = prior.len();
    if d == 1 {
        return score[0];
    }
    let width = (high - low) as f64;
    let mut paid: Vec<_> = (0..d)
        .map(|i| {
            let weight = product(prior[i], multiplier[i]);
            let gap = (high - multiplier[i]) as f64;
            Paid {
                prior: prior[i],
                weight,
                mass: weight as f64,
                multiplier: multiplier[i],
                score: score[i],
                copies: 0,
                ratio: multiplier[i] as f64 / high as f64,
                gap: gap / high as f64,
                retain: gap / width,
                release: (multiplier[i] - low) as f64 / width,
            }
        })
        .collect();
    for &i in lists.iter().flatten() {
        paid[i].copies += 1;
    }
    let packet = Packet {
        total,
        low,
        high,
        paid,
    };
    let mut out = Mean::default();
    let mut dp = Vec::new();
    let mut consume = |mask: &[u64], w| out.add(w, packet.backup(mask, &mut dp));
    // A wide mask bypasses the cache. A full cache repeats some work but keeps every ticket.
    const LIMIT: usize = 4096;
    let mut cache = Vec::with_capacity(match method {
        Method::Anchor => 0,
        _ if d > 64 => 0,
        Method::Paired => 2 * d + 4,
        Method::Cyclic => lists
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            .saturating_mul(d)
            .min(LIMIT),
    });
    groups(method, lists, d, |mask, w| {
        if mask.len() > 1 || method == Method::Anchor {
            consume(mask, w);
        } else {
            cache.push((mask[0], w));
            if cache.len() == LIMIT {
                merge(&mut cache, &mut consume);
            }
        }
    });
    merge(&mut cache, &mut consume);
    out.value()
}
