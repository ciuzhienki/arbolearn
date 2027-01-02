//! Compile a complete-skill policy from a fitted model. No outcome bank is visible here.

use crate::observation::{BASE, DELAY, Model};

pub const H: [usize; 5] = [22, 26, 30, 34, 42];
pub const FAST: [usize; 6] = [14, 12, 8, 6, 2, 0];
pub const TIMES: usize = 22;
#[derive(Clone, Copy)]
pub struct Task {
    pub limit: usize,
    pub checkpoint: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Table(pub [u32; 5]);

impl Table {
    pub fn literal(mask: usize) -> Self {
        assert!(mask < 32);
        Self(std::array::from_fn(|s| {
            if mask >> s & 1 != 0 { u32::MAX } else { 0 }
        }))
    }

    pub fn action(self, h: usize, s: usize) -> usize {
        assert!(h >= FAST[s]);
        let protected = 2 * s;
        let forced = h < BASE[protected] + FAST[s + 1];
        protected + usize::from(forced || self.0[s] >> (h / 2) & 1 == 1)
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Value {
    pub cost: f64,
    pub goal: f64,
}

impl Value {
    pub fn mix(self, other: Self, w: f64) -> Self {
        Self {
            cost: self.cost * (1. - w) + w * other.cost,
            goal: self.goal * (1. - w) + w * other.goal,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Point {
    pub policy: Table,
    pub value: Value,
}

#[derive(Clone, Copy)]
pub struct Blend {
    pub left: Point,
    pub right: Point,
    pub weight: f64,
    pub rounds: usize,
    pub failed: bool,
}

impl Blend {
    pub fn single(point: Point) -> Self {
        Self {
            left: point,
            right: point,
            weight: 0.,
            rounds: 0,
            failed: false,
        }
    }

    pub fn value(&self) -> Value {
        self.left.value.mix(self.right.value, self.weight)
    }
}

struct Leaders {
    cost: [[f64; 5]; TIMES],
    policy: Table,
}

impl Task {
    pub fn back(self, s: usize) -> usize {
        if self.checkpoint {
            s.saturating_sub(1)
        } else {
            0
        }
    }

    // Every entry depends on strictly smaller remaining times.
    pub fn solve(self, m: &Model, price: f64, mask: Option<usize>) -> Point {
        self.compile(m, price, mask, None)
    }

    pub fn refresh(self, m: &Model) -> Table {
        let mut leaders = Leaders {
            cost: [[f64::INFINITY; 5]; TIMES],
            policy: Table::default(),
        };
        for mask in 0..32 {
            self.compile(m, 0., Some(mask), Some(&mut leaders));
        }
        leaders.policy
    }

    pub fn finish(self, m: &Model) -> Table {
        self.compile(m, f64::INFINITY, None, None).policy
    }

    fn compile(
        self,
        m: &Model,
        price: f64,
        mask: Option<usize>,
        mut leaders: Option<&mut Leaders>,
    ) -> Point {
        let mut table = [[Value::default(); 6]; TIMES];
        let mut policy = Table::default();
        for h in (0..=self.limit).step_by(2) {
            table[h / 2][5].goal = 1.;
            for s in 0..5 {
                if h < FAST[s] {
                    table[h / 2][s].cost = h as f64;
                    continue;
                }
                let forecast = |j: usize| {
                    let p = m.fall[j];
                    let branch = |d: usize| {
                        if d > h {
                            return Value {
                                cost: h as f64,
                                goal: 0.,
                            };
                        }
                        let future = &table[(h - d) / 2];
                        let mut out = future[s + 1].mix(future[self.back(s)], p);
                        out.cost += d as f64 + 99. * p;
                        out
                    };
                    branch(BASE[j]).mix(branch(BASE[j] + DELAY), m.lag[j])
                };
                let a = 2 * s;
                let can_slow = h >= BASE[a] + FAST[s + 1];
                let (fast, value) = match mask {
                    Some(code) => {
                        let fast = !can_slow || code >> s & 1 == 1;
                        (fast, forecast(a + usize::from(fast)))
                    }
                    None if can_slow => {
                        let slow = forecast(a);
                        let fast = forecast(a + 1);
                        let prefer = if price.is_infinite() {
                            slow.goal > fast.goal
                                || slow.goal == fast.goal && slow.cost <= fast.cost
                        } else {
                            slow.cost - fast.cost <= price * (slow.goal - fast.goal)
                        };
                        if prefer { (false, slow) } else { (true, fast) }
                    }
                    None => (true, forecast(a + 1)),
                };
                if fast {
                    policy.0[s] |= 1 << (h / 2);
                }
                if let Some(top) = leaders.as_mut()
                    && value.cost < top.cost[h / 2][s]
                {
                    top.cost[h / 2][s] = value.cost;
                    let bit = 1 << (h / 2);
                    let word = &mut top.policy.0[s];
                    *word = (*word & !bit) | if fast { bit } else { 0 };
                }
                table[h / 2][s] = value;
            }
        }
        Point {
            policy,
            value: table[self.limit / 2][0],
        }
    }

    pub fn fixed(self, m: &Model) -> (usize, Point) {
        let mut best = (0, self.solve(m, 0., Some(0)));
        for mask in 1..32 {
            let candidate = self.solve(m, 0., Some(mask));
            if candidate.value.cost < best.1.value.cost {
                best = (mask, candidate);
            }
        }
        best
    }

    // Intersect the supporting line with the envelope of deterministic policies.
    pub fn constrained(self, m: &Model, route: Point, free: Point) -> Blend {
        let target = route.value.goal;
        if free.value.goal + 1e-10 >= target {
            return Blend::single(free);
        }
        let fallback = |rounds| Blend {
            rounds,
            failed: true,
            ..Blend::single(route)
        };
        let (mut left, mut right) = (free, route);
        for rounds in 1..=64 {
            let gap = right.value.goal - left.value.goal;
            if gap <= 0. {
                return fallback(rounds - 1);
            }
            let price = (right.value.cost - left.value.cost) / gap;
            if !price.is_finite() || price < -1e-8 {
                return fallback(rounds - 1);
            }
            let next = self.solve(m, price, None);
            let gain =
                left.value.cost - next.value.cost + price * (next.value.goal - left.value.goal);
            if gain <= 1e-9 {
                if gain < -1e-7 {
                    return fallback(rounds);
                }
                let weight = (target - left.value.goal) / gap;
                if !(0.0..=1.).contains(&weight) {
                    return fallback(rounds);
                }
                return Blend {
                    left,
                    right,
                    weight,
                    rounds,
                    failed: false,
                };
            }
            if next.value.goal >= target {
                right = next;
            } else {
                left = next;
            }
        }
        fallback(64)
    }
}
