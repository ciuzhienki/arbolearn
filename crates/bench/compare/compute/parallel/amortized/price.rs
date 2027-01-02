//! Price construction for the two-resource screen.

use super::{Pair, Plan, UNIT, dot};

pub const H: usize = 1;
pub const F: usize = 2;
pub const P: usize = 3;
pub const G: usize = 4;
pub const AXIS: usize = 5;
pub const ITERATE: usize = 6;

fn rounded(x: i128, y: i128) -> i64 {
    assert!(x >= 0 && y > 0);
    let (q, r) = (x / y, x % y);
    i64::try_from(q + i128::from(r * 2 > y || (r * 2 == y && q % 2 == 1))).unwrap()
}

pub struct Features {
    total: i64,
    size: Pair,
    gap: Pair,
}

impl Features {
    pub fn new(plan: &Plan) -> Self {
        let mut total = 0;
        let mut size = [0; 2];
        for row in &plan.stages {
            let mut r = 0;
            let mut c = [0; 2];
            for job in row {
                r = r.max(job.reward);
                c[0] = c[0].max(job.cost[0]);
                c[1] = c[1].max(job.cost[1]);
            }
            total += r;
            size[0] += c[0];
            size[1] += c[1];
        }
        let gap = std::array::from_fn(|j| (size[j] - plan.limit[j]).max(0));
        Self { total, size, gap }
    }

    pub fn predict(&self, method: usize, index: usize) -> Pair {
        assert!(index < 729);
        let k = index as i128;
        let r = i128::from(UNIT * self.total);
        let m = self.size.map(|x| i128::from(x.max(1)));
        let g = self.gap.map(i128::from);
        let d = m[0] * m[1];
        let x = [g[0] * m[1], g[1] * m[0]];
        let sum = (x[0] + x[1]).max(1);
        std::array::from_fn(|j| {
            if self.size[j] == 0 {
                return 0;
            }
            match method {
                H => rounded(r * g[j], m[j] * m[j]),
                F => rounded(r * [k / 27, k % 27][j], 13 * m[j]),
                P => rounded(r * g[j] * k, 91 * m[j] * m[j]),
                G => {
                    let lead = (x[j] - x[1 - j]).max(0);
                    let numerator = (k / 81 * x[j] + k % 9 * lead) * sum + (k / 9 % 9) * x[j] * d;
                    rounded(r * numerator, 4 * m[j] * d * sum)
                }
                _ => panic!("not a fitted or heuristic price"),
            }
        })
    }
}

pub fn dual(plan: &Plan, price: Pair) -> i64 {
    let mut total = dot(price, plan.limit);
    for row in &plan.stages {
        let mut best = 0;
        for job in row {
            best = best.max(UNIT * job.reward - dot(price, job.cost));
        }
        total += best;
    }
    total
}

fn iterate(plan: &Plan) -> Pair {
    let f = Features::new(plan);
    let mut price = f.predict(H, 0);
    let mut best = (i64::MAX, price);
    for i in 1..=9 {
        let mut cost = [0; 2];
        let mut value = dot(price, plan.limit);
        for row in &plan.stages {
            let mut gain = 0;
            let mut use_now = [0; 2];
            for job in row {
                let adjusted = UNIT * job.reward - dot(price, job.cost);
                if adjusted > gain {
                    gain = adjusted;
                    use_now = job.cost;
                }
            }
            value += gain;
            cost[0] += use_now[0];
            cost[1] += use_now[1];
        }
        if value < best.0 {
            best = (value, price);
        }
        if i < 9 {
            for j in 0..2 {
                let n = i * f.size[j].max(1).pow(2);
                let a = price[j] * n + UNIT * f.total * (cost[j] - plan.limit[j]);
                price[j] = rounded(i128::from(a.max(0)), i128::from(n));
            }
        }
    }
    best.1
}

// Each stage has at most two paid jobs. Its upper convex hull contributes at most two positive marginal gains.
fn axis(plan: &Plan, j: usize) -> (i64, usize) {
    let mut slopes = Vec::with_capacity(2 * plan.stages.len());
    for row in &plan.stages {
        let mut options = [(0, 0); 2];
        for (out, item) in options.iter_mut().zip(&row[1..]) {
            *out = (item.cost[j], item.reward);
        }
        options.sort_unstable();
        let [(a, x), (b, y)] = options;
        if x >= y {
            if a > 0 {
                slopes.push((a, x));
            }
        } else if a == b || x * b <= y * a {
            slopes.push((b, y));
        } else {
            slopes.push((a, x));
            slopes.push((b - a, y - x));
        }
    }
    slopes.sort_unstable_by(|&(a, x), &(b, y)| (a * y).cmp(&(b * x)));
    let mut budget = plan.limit[j];
    for (size, gain) in slopes {
        if budget < size {
            let tick = UNIT * gain / size;
            if tick * size == UNIT * gain {
                return (tick, 0);
            }
            let evaluate = |p| {
                let mut single = [0; 2];
                single[j] = p;
                dual(plan, single)
            };
            return (tick + i64::from(evaluate(tick + 1) < evaluate(tick)), 2);
        }
        budget -= size;
    }
    (0, 0)
}

pub fn choose(plan: &Plan, method: usize, k: usize) -> (Pair, usize) {
    match method {
        0 => ([0; 2], 0),
        H..=G => (Features::new(plan).predict(method, k), 0),
        AXIS => {
            let (x, a) = axis(plan, 0);
            let (y, b) = axis(plan, 1);
            ([x, y], a + b)
        }
        ITERATE => (iterate(plan), 9),
        _ => panic!("unknown price"),
    }
}
