//! A single batch of independent scored draws. The model must be fixed.
//! A terminal ticket is always accepted. See the endpoint proof in the research tree.

#[path = "behavior.rs"]
pub mod behavior;
#[path = "sampler/coupling.rs"]
mod coupling;
pub use coupling::{Pair, Redistribution};
#[path = "sampler/improvement.rs"]
mod improvement;
#[path = "sampler/index.rs"]
mod index;
#[cfg(test)]
#[path = "sampler/law.rs"]
mod law;
#[cfg(test)]
#[path = "sampler/tests.rs"]
mod tests;
#[path = "sampler/value.rs"]
pub(crate) mod value;
use index::Index;
pub use value::Training;

fn product(a: u64, b: u64) -> u128 {
    u128::from(a) * u128::from(b)
}

// Integer reduction can retry. The list bound is not a bound on random bits.
pub(crate) fn below(next: &mut impl FnMut() -> u64, limit: u128) -> u128 {
    debug_assert_ne!(limit, 0);
    if let Ok(n) = u64::try_from(limit) {
        loop {
            let value = product(next(), n);
            let tail = value as u64;
            if tail >= n || tail >= n.wrapping_neg() % n {
                return value >> 64;
            }
        }
    }
    let reject = limit.wrapping_neg() % limit;
    loop {
        let value = (u128::from(next()) << 64) | u128::from(next());
        if value >= reject {
            return value % limit;
        }
    }
}

// Reuse the union scratch. Zero or MAX means new to this list, one means seen once. Later positions are stored with an offset of two.
fn compact(mut row: Vec<usize>, slots: &mut [usize]) -> Option<Vec<usize>> {
    for j in 0..row.len() {
        let state = slots.get_mut(*row.get(j)?)?;
        *state = match *state {
            0 | usize::MAX => 1,
            other => {
                if let Some(old) = other.checked_sub(2) {
                    *row.get_mut(old)? = usize::MAX;
                }
                j + 2
            }
        };
    }
    row.retain(|&i| i != usize::MAX);
    if row.capacity() > row.len() * 2 {
        row.shrink_to_fit();
    }
    Some(row)
}

struct Menu<'a> {
    prior: &'a [u64],
    cumulative: Vec<u64>,
    unseen: Option<Index>,
    total: u64,
    terminal: u128,
    width: u64,
}

impl<'a> Menu<'a> {
    fn new(prior: &'a [u64], low: u64, high: u64) -> Result<Self, &'static str> {
        if prior.is_empty() || low == 0 || low >= high || prior.contains(&0) {
            return Err("expected positive priors and strict positive bounds");
        }
        let mut cumulative = Vec::with_capacity(prior.len());
        let mut sum = 0_u64;
        for &p in prior {
            sum = sum.checked_add(p).ok_or("prior overflow")?;
            cumulative.push(sum);
        }
        Ok(Self {
            prior,
            cumulative,
            unseen: None,
            total: sum,
            terminal: product(sum, low),
            width: high - low,
        })
    }

    // When a list averages at most one ticket per menu slot, try that many literal tickets. Preserve all of them on overflow.
    fn prefix(
        &mut self,
        low: u64,
        slots: &mut [usize],
        pick: &mut impl FnMut(u128) -> u128,
    ) -> Option<Vec<usize>> {
        let high = low + self.width;
        if u128::from(high) > product(self.prior.len() as u64, low) {
            return self.row(low, pick);
        }
        let mut row = Vec::new();
        for _ in 0..self.prior.len() {
            let rank = pick(self.total.into()) as u64;
            row.push(self.cumulative.partition_point(|&end| end <= rank));
            if pick(high.into()) < low.into() {
                return compact(row, slots);
            }
        }
        row.extend(self.row(low, pick)?);
        compact(row, slots)
    }

    fn row(&mut self, low: u64, pick: &mut impl FnMut(u128) -> u128) -> Option<Vec<usize>> {
        let unused = self
            .unseen
            .get_or_insert_with(|| Index::new(self.prior.iter().copied()));
        let mut first = Vec::new();
        let last = loop {
            // Skip nonterminal tickets on labels already discovered.
            let limit = self.terminal + product(unused.total, self.width);
            let digit = pick(limit);
            if digit < self.terminal {
                let rank = (digit / u128::from(low)) as u64;
                break self.cumulative.partition_point(|&end| end <= rank);
            }
            let rank = ((digit - self.terminal) / u128::from(self.width)) as u64;
            let i = unused.select(rank);
            let p = *self.prior.get(i)?;
            unused.remove(i, p);
            first.push((i, p));
        };

        // Only labels still missing from the suffix need another endpoint.
        for (i, p) in &mut first {
            if *i == last {
                *p = 0;
            }
        }
        let mut missing = Index::new(first.iter().map(|&(_, p)| p));
        let mut row = vec![last];
        while !first.is_empty() {
            // At each gap the end mass depends on this prefix, not the full set.
            let end = self.terminal + product(unused.total, self.width);
            while missing.total != 0 {
                let digit = pick(end + product(missing.total, self.width));
                if digit < end {
                    break;
                }
                let k = missing.select(((digit - end) / u128::from(self.width)) as u64);
                let (label, mass) = first.get_mut(k)?;
                row.push(*label);
                missing.remove(k, std::mem::take(mass));
            }
            let (i, p) = first.pop()?;
            if p != 0 {
                missing.remove(first.len(), p);
            }
            row.push(i);
            unused.restore(i, *self.prior.get(i)?);
        }
        row.reverse();
        Some(row)
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Span {
    #[default]
    Absent,
    Single,
    First,
    Open,
}

// Includes the gap before the terminal. A label spanning it can still win before the terminal, even if the given word has no adjacent repeats.
fn winner(
    row: &[usize],
    prior: &[u64],
    m: &[u64],
    low: u64,
    high: u64,
    upper: u128,
    pick: &mut impl FnMut(u128) -> u128,
) -> Option<usize> {
    let mut span = vec![Span::Absent; prior.len()];
    for &i in row {
        let slot = span.get_mut(i)?;
        *slot = if *slot == Span::Absent {
            Span::Single
        } else {
            Span::First
        };
    }
    let mut success = 0_u128;
    let mut rejected = 0_u128;
    for (j, &i) in row.iter().enumerate() {
        if success != 0 {
            let mut digit = pick(upper - rejected);
            if digit < success {
                // A hidden ticket won. Resolve its label once per list at most.
                for (k, ((s, &p), &x)) in span.iter().zip(prior).zip(m).enumerate() {
                    if *s == Span::Open {
                        let weight = product(p, x - low);
                        if digit < weight {
                            return Some(k);
                        }
                        digit -= weight;
                    }
                }
                return None;
            }
        }
        let x = *m.get(i)?;
        if j + 1 == row.len() || pick(u128::from(high - low)) < u128::from(x - low) {
            return Some(i);
        }
        let p = *prior.get(i)?;
        let slot = span.get_mut(i)?;
        match *slot {
            Span::First => {
                success += product(p, x - low);
                rejected += product(p, high - x);
                *slot = Span::Open;
            }
            Span::Open => {
                success -= product(p, x - low);
                rejected -= product(p, high - x);
                *slot = Span::Single;
            }
            Span::Single | Span::Absent => {}
        }
    }
    None
}

pub struct Plan {
    size: usize,
    low: u64,
    high: u64,
    total: u64,
    prior: Vec<u64>,
    needs: Vec<usize>,
    rows: Vec<Vec<usize>>,
}

impl Plan {
    /// Commit to the full paid union before querying any label.
    pub fn draw(
        prior: &[u64],
        low: u64,
        high: u64,
        k: usize,
        next: &mut impl FnMut() -> u64,
    ) -> Result<Self, &'static str> {
        if k == 0 {
            return Err("expected at least one draw");
        }
        let mut menu = Menu::new(prior, low, high)?;
        let total = menu.total;
        let mut rows = Vec::new();
        rows.try_reserve_exact(k).map_err(|_| "too many draws")?;
        let mut slots = vec![usize::MAX; prior.len()];
        for _ in 0..k {
            let row = menu
                .prefix(low, &mut slots, &mut |limit| below(next, limit))
                .ok_or("invalid endpoint")?;
            for &i in &row {
                *slots.get_mut(i).ok_or("missing label")? = 0;
            }
            rows.push(row);
        }
        let mut needs = Vec::new();
        let mut paid = Vec::new();
        for (i, slot) in slots.iter_mut().enumerate() {
            if *slot == 0 {
                *slot = needs.len();
                needs.push(i);
                paid.push(*prior.get(i).ok_or("missing prior")?);
            }
        }
        for i in rows.iter_mut().flatten() {
            *i = *slots.get(*i).ok_or("missing slot")?;
        }
        Ok(Self {
            size: prior.len(),
            low,
            high,
            total,
            prior: paid,
            needs,
            rows,
        })
    }

    /// Original menu indices in ascending order. Obtain one score per index.
    pub fn needs(&self) -> &[usize] {
        &self.needs
    }

    /// Indices into `needs`. Each label appears once or twice per list.
    pub fn lists(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// Return one index into `needs` per draw. Never reuse the same plan.
    pub fn finish(
        self,
        multipliers: &[u64],
        next: &mut impl FnMut() -> u64,
    ) -> Result<Vec<usize>, &'static str> {
        self.resolve(multipliers, next, |_, winner| Some(winner))
    }

    fn check_multipliers(&self, multipliers: &[u64]) -> Result<(), &'static str> {
        if multipliers.len() != self.needs.len()
            || multipliers
                .iter()
                .any(|m| !(self.low..=self.high).contains(m))
        {
            return Err("invalid paid multipliers");
        }
        Ok(())
    }

    fn resolve<T>(
        &self,
        multipliers: &[u64],
        next: &mut impl FnMut() -> u64,
        mut output: impl FnMut(usize, usize) -> Option<T>,
    ) -> Result<Vec<T>, &'static str> {
        self.check_multipliers(multipliers)?;
        self.rows
            .iter()
            .map(|row| {
                winner(
                    row,
                    &self.prior,
                    multipliers,
                    self.low,
                    self.high,
                    product(self.total, self.high),
                    &mut |limit| below(next, limit),
                )
                .and_then(|won| output(*row.first()?, won))
                .ok_or("incomplete list")
            })
            .collect()
    }
}
