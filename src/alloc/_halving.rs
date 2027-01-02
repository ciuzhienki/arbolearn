/// Largest candidate set whose first round fits the nominal phase budget.
/// For each possible number of phases, the width is at most both 2^phases and budget / phases. Stop at the first intersection of these two bounds.
/// Keep one candidate even at zero visits so the prior can still recommend a move.
#[must_use]
pub fn candidate_limit(budget: u32) -> u32 {
    let mut width = 1;
    for levels in 1..u32::BITS {
        let affordable = budget / levels;
        if affordable <= width {
            break;
        }
        width = affordable.min(1 << levels);
    }
    width
}

/// The number of visits that the considered root actions must have before each simulation of sequential halving, for `m` considered actions and a budget of `n` simulations.
///
/// This is a port of `get_sequence_of_considered_visits` in `mctx/_src/seq_halving.py`: each phase adds `max(1, floor(n / (ceil(log2 m) * m_r)))` visits to each of the `m_r` survivors, the survivors halve down to two, phases with two survivors repeat until the sequence reaches `n` entries, and with `m <= 1` the single action receives every visit.
#[must_use]
pub fn considered_visits(m: u32, n: u32) -> Vec<u32> {
    let mut sequence = Vec::with_capacity(n as usize);
    let mut before = 0;
    for (survivors, quota) in phases(m, n) {
        for count in before..quota {
            sequence.extend(std::iter::repeat_n(count, survivors));
        }
        before = quota;
    }
    sequence
}

/// The number of survivors and their cumulative visit quota at each elimination. Even a very large budget needs at most one entry per halving and one for a partial final round.
pub fn phases(m: u32, n: u32) -> Vec<(usize, u32)> {
    let mut phases = Vec::new();
    let mut quota = 0;
    for (width, visits) in Rounds::new(m.max(1), n, 2, 1) {
        let Passes { full, extra } = Passes::new(visits, width);
        if full != 0 {
            quota += full;
            phases.push((width as usize, quota));
        }
        if extra != 0 {
            phases.push((extra as usize, quota + 1));
        }
    }
    phases
}

/// Rank a completed phase in the caller's tie order and return whether a
/// cut saw distinct ranks. A shuffled input gives a seeded tie break. The
/// surviving order also matters to the next pass, even without a cut.
pub(crate) fn eliminate<T: Copy>(
    slots: &mut Vec<T>,
    keep: usize,
    rank: impl Fn(T, T) -> std::cmp::Ordering,
) -> bool {
    if keep == 1
        && let Some((winner, rest)) = slots.split_first_mut()
    {
        // No runner-up is observable. A strict improvement keeps the
        // earliest best slot without sorting the losing candidates.
        let mut distinct = false;
        for &candidate in rest.iter() {
            let order = rank(candidate, *winner);
            distinct |= !order.is_eq();
            if order.is_lt() {
                *winner = candidate;
            }
        }
        slots.truncate(1);
        return distinct;
    }
    slots.sort_by(|&a, &b| rank(a, b));
    let distinct = keep < slots.len()
        && matches!((slots.first(), slots.last()), (Some(&a), Some(&b)) if !rank(a, b).is_eq());
    slots.truncate(keep);
    distinct
}

/// Split a fixed budget into cyclic passes over a nonempty menu. A partial last pass visits the first `extra` slots in schedule order.
#[derive(Clone, Copy)]
pub(crate) struct Passes {
    pub(crate) full: u32,
    pub(crate) extra: u32,
}

impl Passes {
    pub(crate) fn new(visits: u32, width: u32) -> Self {
        Self {
            full: visits / width,
            extra: visits % width,
        }
    }

    pub(crate) fn visits(self, slot: u32) -> u32 {
        self.full + u32::from(slot < self.extra)
    }
}

// One entry per elimination barrier. A partial final round changes how many slots get another draw, never the number of eligible finalists.
// Keep these distinct even though the finite search only needs quotas.
#[derive(Clone)]
pub(crate) struct Rounds {
    width: u32,
    floor: u32,
    nominal: u32,
    initial: u32,
    remaining: u32,
}

impl Rounds {
    // Pick the widest menu with full initial coverage. A singleton fixes the width. Lazy populations also need the budget's capacity. Discrete phases can truncate the first pass and use `new` directly.
    pub(crate) fn covered(
        widths: std::ops::RangeInclusive<u32>,
        budget: u32,
        floor: u32,
        initial: u32,
    ) -> Option<(Self, u32)> {
        let capacity = budget.checked_div(initial)?;
        let width = capacity.min(*widths.end());
        if floor == 0 || floor > width || !widths.contains(&width) {
            return None;
        }
        Some((Self::new(width, budget, floor, initial), capacity))
    }

    fn new(width: u32, budget: u32, floor: u32, initial: u32) -> Self {
        debug_assert!(width > 0 && floor > 0 && initial > 0);
        let floor = floor.min(width);
        // At a floor of two this is ceil(log2(width)) for width >= 2.
        let levels = 1 + u32::BITS - (width.div_ceil(floor) - 1).leading_zeros();
        Self {
            width,
            floor,
            nominal: budget / levels,
            initial,
            remaining: budget,
        }
    }
}

impl Iterator for Rounds {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let width = self.width;
        let visits = if width == self.floor {
            self.remaining
        } else {
            let count = (self.nominal / width).max(self.initial);
            count.saturating_mul(width).min(self.remaining)
        };
        self.remaining -= visits;
        self.width = (width / 2).max(self.floor);
        self.initial = 1;
        Some((width, visits))
    }
}

/// The highest common visit count affordable for the current survivors under their phase quota. Edges already above it keep their counts. Only the incomplete round at the end needs comparison by score.
pub(crate) fn full_rounds(
    counts: impl Iterator<Item = u32> + Clone,
    quota: u32,
    packet: u32,
) -> u32 {
    // One counter per candidate, at most u32::MAX counters. The sum plus one u32 packet still fits in u64. Their new average bounds the minimum from above and is attainable when nobody is ahead.
    let (mut minimum, mut maximum, mut width) = (u32::MAX, 0, 0u64);
    let mut total = u64::from(packet);
    for n in counts.clone() {
        minimum = minimum.min(n);
        maximum = maximum.max(n);
        width += 1;
        total += u64::from(n);
    }
    if width == 0 {
        return 0;
    }
    let average = (total / width).min(u64::from(quota)) as u32;
    if average >= maximum {
        return average;
    }
    let mut low = minimum.min(quota);
    let mut high = low.saturating_add(packet).min(average);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let cost: u64 = counts
            .clone()
            .map(|n| u64::from(mid.saturating_sub(n)))
            .sum();
        if cost <= u64::from(packet) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_passes_preserve_the_budget_and_menu_order() {
        for width in 1..=33 {
            for budget in (0..=100).chain([u32::MAX - 1, u32::MAX]) {
                let passes = Passes::new(budget, width);
                let counts: Vec<_> = (0..width).map(|i| passes.visits(i)).collect();
                assert_eq!(counts.iter().copied().sum::<u32>(), budget);
                assert!(counts.windows(2).all(|x| x[0] >= x[1]));
                assert!(counts[0] - counts[width as usize - 1] <= 1);
            }
        }
    }

    #[test]
    fn the_last_round_can_be_shorter_than_the_survivor_set() {
        let plan = |m, n, k, r| super::Rounds::new(m, n, k, r).collect::<Vec<_>>();
        assert_eq!(plan(48, 192, 12, 1), [(48, 48), (24, 48), (12, 96)]);
        assert_eq!(plan(48, 192, 12, 2), [(48, 96), (24, 48), (12, 48)]);
        assert_eq!(plan(12, 26, 4, 2), [(12, 24), (6, 2)]);
        assert_eq!(plan(1, 0, 2, 1), []);
        assert_eq!(plan(1, u32::MAX, 2, 1), [(1, u32::MAX)]);
        assert_eq!(
            plan(u32::MAX, u32::MAX, 2, u32::MAX),
            [(u32::MAX, u32::MAX)]
        );
    }

    #[test]
    fn elimination_keeps_the_seeded_order_and_reports_only_actual_cuts() {
        for len in 0..=6 {
            for mut ranks in 0..3usize.pow(len) {
                let menu = (0..len)
                    .map(|id| {
                        let value = ranks % 3;
                        ranks /= 3;
                        (value, id)
                    })
                    .collect::<Vec<_>>();
                let mut full = menu.clone();
                full.sort_by_key(|&(score, _)| std::cmp::Reverse(score));
                let distinct = full.first().map(|r| r.0) != full.last().map(|r| r.0);
                for keep in 1..=len as usize + 1 {
                    let mut slots = menu.clone();
                    let ranked = super::eliminate(&mut slots, keep, |a, b| b.0.cmp(&a.0));
                    assert_eq!(ranked, keep < menu.len() && distinct);
                    assert!(slots.iter().eq(full.iter().take(keep)));
                }
            }
        }
    }

    #[test]
    fn candidate_limit_is_maximal_even_for_large_budgets() {
        let cost = |m: u32| u64::from(m) * u64::from(u32::BITS - (m - 1).leading_zeros());
        for n in (0..=4096).chain([1 << 20, 1 << 31, u32::MAX]) {
            let m = candidate_limit(n);
            assert!(cost(m) <= u64::from(n) && cost(m + 1) > u64::from(n));
        }
        assert_eq!(
            [0, 1, 16, 64, 256, 800].map(candidate_limit),
            [1, 1, 5, 16, 42, 114]
        );
    }

    #[test]
    fn matches_mctx_by_hand() {
        // Worked by hand from the Python source: m = 4, n = 10 gives one round of four, then two rounds of two, then truncation.
        assert_eq!(considered_visits(4, 10), vec![0, 0, 0, 0, 1, 1, 2, 2, 3, 3]);
        // m = 1 gives every visit to the single action.
        assert_eq!(considered_visits(1, 4), vec![0, 1, 2, 3]);
        assert_eq!(considered_visits(0, 3), vec![0, 1, 2]);
        // m = 3: log2max = 2; first phase extra = max(1, 6 / 6) = 1, then two survivors with extra = max(1, 6 / 4) = 1.
        assert_eq!(considered_visits(3, 6), vec![0, 0, 0, 1, 1, 2]);
    }

    #[test]
    fn a_budget_below_one_round_is_truncated() {
        // m = 16 with n = 5: one round of sixteen is cut after five entries.
        assert_eq!(considered_visits(16, 5), vec![0; 5]);
    }

    #[test]
    fn bulk_rounds_fill_the_largest_affordable_level_without_passing_the_quota() {
        for counts in [[0, 0, 0], [3, 0, 1], [1, 6, 4], [4, 2, 8]] {
            for quota in 0..12 {
                for k in 0..40 {
                    let level = full_rounds(counts.into_iter(), quota, k);
                    let cost = |x: u32| counts.iter().map(|&n| x.saturating_sub(n)).sum::<u32>();
                    assert!(level <= quota && cost(level) <= k);
                    assert!(level == quota || cost(level + 1) > k);
                }
            }
        }
        assert_eq!(full_rounds(std::iter::empty(), 9, 4), 0);
        let top = u32::MAX;
        // A packet catches a single cancelled visit before the next complete round. Both the old and new totals exceed u32.
        for k in 0_u32..8 {
            let counts = [top - 1, top - 2, top - 1];
            let expected = (top - 2).saturating_add(k.div_ceil(3));
            assert_eq!(full_rounds(counts.into_iter(), top, k), expected);
        }
        assert_eq!(
            full_rounds([0, 0].into_iter(), u32::MAX, u32::MAX),
            u32::MAX / 2
        );
    }

    #[test]
    fn large_budgets_need_only_the_elimination_phases() {
        assert_eq!(
            phases(2, u32::MAX),
            [(2, 2_147_483_647), (1, 2_147_483_648)]
        );
        assert_eq!(phases(1, u32::MAX), [(1, u32::MAX)]);
        assert_eq!(considered_visits(u32::MAX, 3), [0, 0, 0]);
        let schedule = phases(16, u32::MAX);
        assert!(schedule.len() <= 5);
        let mut previous = 0;
        let mut total = 0_u64;
        for (survivors, quota) in schedule {
            total += survivors as u64 * u64::from(quota - previous);
            previous = quota;
        }
        assert_eq!(total, u64::from(u32::MAX));
    }

    /// The original per-candidate simulation, independent of the compact quotas.
    fn reference(m: u32, n: u32) -> Vec<u32> {
        if m <= 1 {
            return (0..n).collect();
        }
        // ceil(log2 m) for m >= 2.
        let log2max = u32::BITS - (m - 1).leading_zeros();
        let mut sequence = Vec::with_capacity(n as usize);
        let mut visits = vec![0_u32; m as usize];
        let mut considered = m;
        while sequence.len() < n as usize {
            let extra = (n / log2max.saturating_mul(considered)).max(1);
            for _ in 0..extra {
                let survivors = visits.iter_mut().take(considered as usize);
                for v in survivors {
                    sequence.push(*v);
                    *v += 1;
                }
            }
            considered = (considered / 2).max(2);
        }
        sequence.truncate(n as usize);
        sequence
    }

    #[test]
    fn phases_match_the_simulated_schedule_including_truncated_rounds() {
        for m in 0..40 {
            for n in 0..300 {
                assert_eq!(considered_visits(m, n), reference(m, n), "m {m} n {n}");
            }
        }
    }
}
