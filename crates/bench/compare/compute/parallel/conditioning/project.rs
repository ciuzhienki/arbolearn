//! Experimental scalar readout for four unchanged lists with common bounds.
//! Labels are compressed to the paid rows. The total includes unpaid prior mass.

#[derive(Clone, Copy, Debug)]
pub enum Method {
    Forward,
    Reverse,
    Rotations,
    Set,
}

#[derive(Debug)]
pub struct Packet {
    pub total: u64,
    pub low: u64,
    pub high: u64,
    pub prior: Vec<u64>,
    pub multiplier: Vec<u64>,
    pub score: Vec<f64>,
    pub lists: [Vec<usize>; 4],
}

impl Packet {
    pub fn check(&self) -> Result<(), &'static str> {
        let d = self.prior.len();
        if self.low == 0
            || self.low >= self.high
            || self.prior.contains(&0)
            || self.prior.iter().map(|&x| u128::from(x)).sum::<u128>() > self.total.into()
            || self.multiplier.len() != d
            || self.score.len() != d
            || self
                .multiplier
                .iter()
                .any(|m| !(self.low..=self.high).contains(m))
            || self.score.iter().any(|q| !(-1.0..=1.0).contains(q))
            || self.lists.iter().any(Vec::is_empty)
        {
            return Err("invalid paid rows or bounds");
        }
        let mut seen = vec![false; d];
        for &i in self.lists.iter().flatten() {
            *seen.get_mut(i).ok_or("invalid ticket")? = true;
        }
        if seen.contains(&false) {
            return Err("unused reply");
        }
        Ok(())
    }

    /// Call `check` first. Never choose the Set path by ticket count or elapsed time.
    pub fn estimate(&self, method: Method) -> f64 {
        let high = self.high as f64;
        let bounds = Bounds {
            s: self.low as f64 / high,
            nu: (self.high - self.low) as f64 / high,
            scale: 1. / product(self.total, self.high) as f64,
        };
        let rows: Vec<_> = self
            .prior
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let m = self.multiplier[i];
                Point {
                    count,
                    weight: product(count, m),
                    p: count as f64 / self.total as f64,
                    x: m as f64 / high,
                    lift: (m - self.low) as f64 / high,
                    rem: (self.high - m) as f64 / high,
                    q: self.score[i],
                }
            })
            .collect();
        if matches!(method, Method::Set) {
            return self.set(&rows, bounds);
        }
        let d = rows.len();
        let mut seen = vec![false; d];
        let mut path = Vec::with_capacity(d);
        let mut value = 0.;
        let count = match method {
            Method::Forward => 1,
            Method::Reverse => 2,
            Method::Rotations => 8,
            Method::Set => unreachable!(),
        };
        for j in 0..count {
            path.clear();
            seen.fill(false);
            let mut sums = Sums::default();
            let mut observe = |&i: &usize| {
                if !seen[i] {
                    seen[i] = true;
                    sums.add(rows[i]);
                    let prefix = self.prefix(sums, bounds);
                    path.push((rows[i], prefix));
                }
            };
            let k = j / 2;
            let word = self.lists[k..].iter().chain(&self.lists[..k]).flatten();
            if j % 2 == 0 {
                word.for_each(&mut observe);
            } else {
                word.rev().for_each(&mut observe);
            }
            value += ordered(&path, bounds);
        }
        value / count as f64
    }

    fn prefix(&self, sums: Sums, bounds: Bounds) -> Prefix {
        let lower = product(sums.count, self.low);
        let rest = product(self.total - sums.count, self.high);
        Prefix {
            b: sums.count as f64 / self.total as f64,
            g: (lower + rest) as f64 * bounds.scale,
            gap: (sums.weight - lower) as f64 * bounds.scale,
            pilot: sums.moment / sums.weight as f64,
        }
    }
}

fn product(a: u64, b: u64) -> u128 {
    u128::from(a) * u128::from(b)
}

#[derive(Clone, Copy)]
struct Point {
    count: u64,
    weight: u128,
    p: f64,
    x: f64,
    lift: f64,
    rem: f64,
    q: f64,
}

#[derive(Clone, Copy)]
struct Bounds {
    s: f64,
    nu: f64,
    scale: f64,
}

#[derive(Default, Clone, Copy)]
struct Sums {
    count: u64,
    weight: u128,
    moment: f64,
}

impl Sums {
    fn add(&mut self, i: Point) {
        self.count += i.count;
        self.weight += i.weight;
        self.moment += i.weight as f64 * i.q;
    }
}

#[derive(Default, Clone, Copy)]
struct Prefix {
    b: f64,
    g: f64,
    gap: f64,
    pilot: f64,
}

impl Prefix {
    fn mix(self, i: Point, s: f64) -> f64 {
        let own = self.g * i.x;
        let known = self.gap + s * self.b * i.rem;
        (own * i.q + known * self.pilot) / (own + known)
    }
}

// See order.md. The outer loop advances the first three list probabilities in constant space. There is one stage per discovery in each possible suffix.
fn ordered(path: &[(Point, Prefix)], bounds: Bounds) -> f64 {
    let Bounds { s, nu, .. } = bounds;
    let last = path.last().unwrap().1.g;
    let mut prob = [1., 0., 0., 0.];
    let mut norm = 0.;
    let mut value = 0.;
    for (h, &(_, a)) in path.iter().enumerate() {
        let mut prev = prob[0];
        prob[0] = 0.;
        for j in 1..4 {
            let next = prob[j] + last * prev + nu * last * a.b / a.g * prob[j - 1];
            prev = prob[j];
            prob[j] = next;
        }
        if h + 1 == path.len() {
            let coeff = prob[3] * nu * a.b;
            norm += coeff;
            value += coeff * a.pilot;
            break;
        }
        let mut coeff = prob[3] * last / a.g;
        norm += coeff;
        let inv = 1. / (nu * (a.g + a.gap));
        let mut release = 0.;
        let mut terminal = 0.;
        for (offset, &(i, b)) in path[h + 1..].iter().enumerate() {
            let q = a.mix(i, s) * inv;
            let f = (a.g * i.lift + nu * a.gap) * q;
            let end = i.rem * last * q;
            release += i.p * f;
            terminal += i.p * end;
            let factor = i.rem / (b.g + b.gap);
            let mut stage = f + factor * release;
            if h + offset + 2 == path.len() {
                stage += end + factor * terminal;
            }
            value += coeff * stage;
            coeff *= b.g * factor / nu;
        }
    }
    let score = value / norm;
    assert!(norm > 0. && score.abs() <= 1. + 1e-11);
    score
}

#[derive(Default, Clone, Copy)]
struct Upper {
    u: f64,
    v: f64,
    w: f64,
    j: f64,
}

fn bits(mut mask: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

impl Packet {
    // See positive.md. The experiment limits this path to 256 subset states.
    fn set(&self, rows: &[Point], bounds: Bounds) -> f64 {
        assert!(rows.len() <= 8);
        let Bounds { s, nu, .. } = bounds;
        let n = 1 << rows.len();
        let full = n - 1;
        let mut a = vec![Prefix::default(); n];
        {
            let mut sums = vec![Sums::default(); n];
            for h in 1..n {
                let mut curr = sums[h & (h - 1)];
                curr.add(rows[h.trailing_zeros() as usize]);
                sums[h] = curr;
                a[h] = self.prefix(curr, bounds);
            }
        }
        let scale = a[full].g;
        let mut t = [0.; 8];
        for i in 0..rows.len() {
            t[i] = if full == 1 { 1. } else { a[full ^ (1 << i)].g };
        }
        let mut z = vec![0.; n];
        let mut next = vec![0.; n];
        z[0] = 1.;
        for _ in 0..3 {
            next[0] = 0.;
            for h in 1..n {
                let mut val = scale * a[h].b * z[h];
                for i in bits(h) {
                    let r = h ^ (1 << i);
                    val += t[i] * (scale * z[r] + nu * next[r]);
                }
                next[h] = val / a[h].g;
            }
            std::mem::swap(&mut z, &mut next);
        }
        let mut upper = vec![Upper::default(); n];
        let mut mass = z[full] * a[full].b;
        let mut value = mass * a[full].pilot;
        for h in (1..n).rev() {
            let source = f64::from(h == full);
            let pilot = a[h];
            let mut v = Upper::default();
            for i in bits(full ^ h) {
                let child = upper[h | (1 << i)];
                let row = rows[i];
                v.u += t[i] * child.u;
                v.v += t[i] * row.rem * child.v;
                v.w += t[i] * row.rem * child.w;
                v.j += t[i] * child.w;
                let flow = child.v + pilot.gap * child.w + row.lift * (row.p * child.w + child.j);
                let coeff = z[h] * scale * t[i] * flow / pilot.g;
                mass += coeff;
                value += coeff * pilot.mix(row, s);
            }
            upper[h] = Upper {
                u: (source + nu * v.u) / pilot.g,
                v: (source + v.v) / (pilot.g + pilot.gap),
                w: 0.,
                j: v.j,
            };
            upper[h].w = (upper[h].u + v.w) / (pilot.g + pilot.gap);
        }
        let score = value / mass;
        assert!(mass > 0. && score.abs() <= 1. + 1e-11);
        score
    }
}
