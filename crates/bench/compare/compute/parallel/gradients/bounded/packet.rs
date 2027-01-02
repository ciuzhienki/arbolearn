//! Experimental CPU path for exact scored draws and one bounded backup.
//! Supply independent uniform words, for example || rng.next_u64().
//! The integer comparisons select actions. Only the backup uses f64.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reply {
    pub action: usize,
    pub multiplier: u64,
    pub score: f64,
}

#[derive(Debug, PartialEq)]
pub struct Output {
    pub draws: Vec<Reply>,
    pub value: f64,
}

#[derive(Debug)]
pub struct Plan<'a> {
    prior: &'a [u64],
    low: u64,
    high: u64,
    total: u64,
    rows: Vec<Vec<usize>>,
    needs: Vec<usize>,
}

fn below(next: &mut impl FnMut() -> u64, limit: u128) -> u128 {
    let reject = limit.wrapping_neg() % limit;
    loop {
        let value = (u128::from(next()) << 64) | u128::from(next());
        if value >= reject {
            return value % limit;
        }
    }
}

fn product(p: u64, m: u64) -> u128 {
    u128::from(p) * u128::from(m)
}

impl<'a> Plan<'a> {
    /// Draw the entire query union before receiving any replies. Lists have
    /// geometric lengths, with no hard cap. Total prior mass must fit in u64.
    pub fn draw(
        prior: &'a [u64],
        low: u64,
        high: u64,
        k: usize,
        next: &mut impl FnMut() -> u64,
    ) -> Result<Self, &'static str> {
        if low == 0 || low >= high || k < 2 || prior.is_empty() || prior.contains(&0) {
            return Err("expected positive priors, strict bounds and two or more draws");
        }
        let mut total = 0_u64;
        let mut ends = Vec::with_capacity(prior.len());
        for &p in prior {
            total = total.checked_add(p).ok_or("prior overflow")?;
            ends.push(product(total, high));
        }
        let upper = product(total, high);
        let mut paid = vec![false; prior.len()];
        let mut rows = Vec::new();
        for _ in 0..k {
            let mut row = Vec::new();
            loop {
                let u = below(next, upper);
                let i = ends.partition_point(|&end| end <= u);
                row.push(i);
                paid[i] = true;
                if u < ends[i] - product(prior[i], high - low) {
                    break;
                }
            }
            rows.push(row);
        }
        let needs = (0..prior.len()).filter(|&i| paid[i]).collect();
        Ok(Self {
            prior,
            low,
            high,
            total,
            rows,
            needs,
        })
    }

    /// Request exactly these slots, once each and in this order.
    pub fn needs(&self) -> &[usize] {
        &self.needs
    }

    /// Full occurrence lists, including repeats and the terminal tickets.
    pub fn lists(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// Consume a single packet. A replay with shared lists would correlate draws.
    pub fn finish(
        self,
        replies: &[Reply],
        next: &mut impl FnMut() -> u64,
    ) -> Result<Output, &'static str> {
        if replies.len() != self.needs.len() {
            return Err("reply count");
        }
        let mut paid = vec![None; self.prior.len()];
        for (&action, &reply) in self.needs.iter().zip(replies) {
            if reply.action != action
                || !(self.low..=self.high).contains(&reply.multiplier)
                || !(-1.0..=1.0).contains(&reply.score)
            {
                return Err("invalid action, multiplier or score");
            }
            paid[action] = Some(reply);
        }
        let mut draws = Vec::new();
        let mut output = Weighted::default();
        let mut known = vec![false; self.prior.len()];
        for (h, row) in self.rows.iter().enumerate() {
            let (&last, preceding) = row.split_last().unwrap();
            let chosen = preceding.iter().copied().find(|&i| {
                let u = below(next, product(self.prior[i], self.high - self.low));
                u < product(self.prior[i], paid[i].unwrap().multiplier - self.low)
            });
            draws.push(paid[chosen.unwrap_or(last)].unwrap());
            known.fill(false);
            for (k, other) in self.rows.iter().enumerate() {
                if k != h {
                    for &i in other {
                        known[i] = true;
                    }
                }
            }
            let score = self.backup(row, &known, &paid, replies)?;
            output.add(1., score);
        }
        Ok(Output {
            draws,
            value: output.mean()?,
        })
    }

    fn backup(
        &self,
        row: &[usize],
        known: &[bool],
        paid: &[Option<Reply>],
        replies: &[Reply],
    ) -> Result<f64, &'static str> {
        let mut b = 0;
        let mut a = 0;
        let mut anchor = Weighted::default();
        for reply in replies.iter().filter(|r| known[r.action]) {
            let p = self.prior[reply.action];
            let weight = product(p, reply.multiplier);
            b += p;
            a += weight;
            anchor.add(weight as f64, reply.score);
        }
        let v = anchor.mean()?;
        let d = self.total - b;
        let g = product(d, self.high) + product(b, self.low);
        let keep = g as f64 / (a + product(d, self.high)) as f64;
        let mut outside = Vec::new();
        for &i in row.iter().filter(|&&i| !known[i]) {
            let Reply {
                multiplier: m,
                score,
                ..
            } = paid[i].unwrap();
            let gap = self.high - m;
            let retain = keep * (gap as f64 / (self.high - self.low) as f64);
            // The two nonnegative parts are proportional to d_i and 1-d_i.
            let mut mixture = Weighted::default();
            mixture.add(g as f64 * (m as f64 / self.high as f64), score);
            let low = product(b, self.low);
            mixture.add(
                (a - low) as f64 + low as f64 * (gap as f64 / self.high as f64),
                v,
            );
            outside.push((retain, mixture.mean()?));
        }
        if outside.is_empty() {
            Ok(v)
        } else {
            integrate(&outside)
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Weighted {
    mass: f64,
    value: f64,
}

impl Weighted {
    fn add(&mut self, w: f64, v: f64) {
        self.mass += w;
        self.value += w * v;
    }

    fn increment(&mut self, scale: f64, other: Self) {
        self.mass += scale * other.mass;
        self.value += scale * other.value;
    }

    fn mean(self) -> Result<f64, &'static str> {
        let value = self.value / self.mass;
        if self.mass > 0. && (-1.0..=1.0).contains(&value) {
            Ok(value)
        } else {
            Err("invalid backup")
        }
    }
}

// Forward derivatives of the means of subset products, in the directions
// (1-r) and (1-r)*score. Only the current row of the triangle is needed.
fn integrate(outside: &[(f64, f64)]) -> Result<f64, &'static str> {
    let n = outside.len();
    let mut last = Weighted::default();
    for &(_, score) in outside {
        last.add(1., score);
    }
    if outside.iter().all(|p| p.0 == outside[0].0) {
        return last.mean();
    }
    let mut means = vec![0.; n + 1];
    let mut deriv = vec![Weighted::default(); n + 1];
    means[0] = 1.;
    for (idx, &(r, score)) in outside.iter().enumerate() {
        let t = idx + 1;
        for j in (1..=t).rev() {
            let inc = j as f64 / t as f64;
            let skip = (t - j) as f64 / t as f64;
            let mut next = Weighted::default();
            next.increment(skip, deriv[j]);
            next.increment(inc * r, deriv[j - 1]);
            next.add(inc * (1. - r) * means[j - 1], score);
            deriv[j] = next;
            means[j] = skip * means[j] + inc * r * means[j - 1];
        }
    }
    let mut result = Weighted::default();
    for (j, &v) in deriv.iter().enumerate().skip(1) {
        result.increment(1. / j as f64, v);
    }
    result.increment(means[n] / n as f64, last);
    if (result.mass - 1.).abs() > 1e-11 {
        return Err("mass drift");
    }
    result.mean()
}
