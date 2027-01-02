//! Empirical planning has access only to paid outcomes.

#[derive(Clone, Default)]
struct Row {
    support: u64,
    next: Vec<usize>,
    hits: usize,
    cost: f64,
}

impl Row {
    fn add(&mut self, x: u8) {
        let j = usize::from(x & 63);
        self.support |= 1 << j;
        self.next.push(j);
        self.hits += usize::from(x >> 6);
        let d = self.next.len() as f64 + 2.;
        let risk = if self.hits == 0 {
            1. / (d * d)
        } else {
            (self.hits + 1) as f64 / d
        };
        self.cost = 1. + 99. * risk;
    }
    fn value(&self, v: &[f64], skip: usize) -> f64 {
        let mut z = self.cost * self.next.len() as f64;
        let mut count = 0;
        for &j in &self.next {
            if j != skip {
                z += v[j];
                count += 1;
            }
        }
        z / f64::from(count)
    }
}

pub fn route(graph: &[u64]) -> u64 {
    let mut mask = 1 << graph.len();
    loop {
        let prev = mask;
        for (i, edges) in graph.iter().enumerate().rev() {
            if edges & mask != 0 {
                mask |= 1 << i;
            }
        }
        if prev == mask {
            return mask;
        }
    }
}

#[derive(Default)]
pub struct Plan {
    pub trace: Vec<u8>,
    pub missing: u32,
    pub scans: usize,
    pub edits: usize,
    pub solves: i32,
    pub raw: Vec<usize>,
    pub repaired: Vec<usize>,
    pub shortest: Vec<usize>,
}

fn collect(
    p: usize,
    order: &[usize],
    extra: Option<usize>,
    directed: bool,
    mut draw: impl FnMut(usize, usize) -> u8,
    plan: &mut Plan,
) -> Vec<Row> {
    let k = order.len();
    let n = k / p;
    let mut rows = vec![Row::default(); k];
    let mut graph = vec![0; n];
    for (i, r) in rows.iter_mut().enumerate() {
        r.add(draw(i, 0));
        r.add(draw(i, 1));
        graph[i / p] |= r.support;
    }
    let full = (1u64 << (n + 1)) - 1;
    let mut good = 0;
    for _ in 0..=6 * k {
        let done = extra == Some(plan.trace.len()) || plan.trace.len() == 6 * k;
        if (directed || extra.is_none() || done) && good != full {
            good = route(&graph);
            plan.scans += 1;
        }
        if done || (extra.is_none() && good == full) {
            break;
        }
        let &i = order
            .iter()
            .filter(|&&i| rows[i].next.len() < 8)
            .min_by_key(|&&i| (directed && good & (1 << (i / p)) != 0, rows[i].next.len()))
            .unwrap();
        plan.trace.push(i as u8);
        let t = rows[i].next.len();
        rows[i].add(draw(i, t));
        graph[i / p] |= rows[i].support;
    }
    plan.missing = (full ^ good).count_ones();
    rows
}

fn best(q: &[f64]) -> usize {
    (0..q.len()).min_by(|&i, &j| q[i].total_cmp(&q[j])).unwrap()
}

fn finite(rows: &[Row], p: usize, plan: &mut Plan) {
    let n = rows.len() / p;
    let mut v = vec![0.; n + 1];
    v[n] = -64.;
    let mut q = vec![0.; rows.len()];
    for _ in 0..64 {
        for (slot, row) in q.iter_mut().zip(rows) {
            *slot = row.value(&v, usize::MAX);
        }
        for (s, menu) in q.chunks_exact(p).enumerate() {
            v[s] = menu[best(menu)];
        }
    }
    plan.raw = q.chunks_exact(p).map(best).collect();
    let mut x = plan.raw.clone();
    let mut graph = vec![0; n];
    loop {
        for (s, &a) in x.iter().enumerate() {
            graph[s] = rows[s * p + a].support;
        }
        let good = route(&graph);
        plan.scans += 1;
        let edit = (0..rows.len())
            .filter(|&i| good & (1 << (i / p)) == 0 && good & rows[i].support != 0)
            .min_by(|&i, &j| (q[i] - v[i / p]).total_cmp(&(q[j] - v[j / p])));
        let Some(i) = edit else {
            assert_eq!(n + 1 - good.count_ones() as usize, plan.missing as usize);
            break;
        };
        plan.edits += 1;
        x[i / p] = i % p;
    }
    plan.repaired = x;
}

// Multiply each empirical equation by the row count and move all self-transitions to the diagonal.
fn solve(rows: &[Row], p: usize, x: &[usize]) -> Option<Vec<f64>> {
    let n = x.len();
    let mut a = vec![vec![0.; n + 1]; n];
    for (s, &choice) in x.iter().enumerate() {
        let r = &rows[s * p + choice];
        a[s][s] = r.next.len() as f64;
        a[s][n] = a[s][s] * r.cost;
        for &j in &r.next {
            if j < n {
                a[s][j] -= 1.;
            }
        }
    }
    for i in 0..n {
        let pivot = (i..n)
            .max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))
            .unwrap();
        a.swap(i, pivot);
        if a[i][i].abs() <= 1e-13 {
            return None;
        }
        for j in i + 1..n {
            if a[j][i] != 0. {
                let f = a[j][i] / a[i][i];
                for k in i..=n {
                    a[j][k] -= f * a[i][k];
                }
            }
        }
    }
    let mut v = vec![0.; n + 1];
    for i in (0..n).rev() {
        let sub: f64 = (i + 1..n).map(|j| a[i][j] * v[j]).sum();
        v[i] = (a[i][n] - sub) / a[i][i];
        if !v[i].is_finite() || v[i] <= 0. {
            return None;
        }
    }
    Some(v)
}

fn improve(rows: &[Row], p: usize, plan: &mut Plan) {
    plan.shortest = plan.repaired.clone();
    if plan.missing != 0 {
        return;
    }
    let x = &mut plan.shortest;
    for _ in 0..128 {
        plan.solves += 1;
        let Some(v) = solve(rows, p, x) else {
            break;
        };
        let mut change = false;
        for (s, menu) in rows.chunks_exact(p).enumerate() {
            let mut q = [f64::INFINITY; 4];
            for (a, r) in menu.iter().enumerate() {
                q[a] = r.value(&v, s);
            }
            let choice = best(&q);
            if q[choice] + 1e-9 < q[x[s]] {
                x[s] = choice;
                change = true;
            }
        }
        if !change {
            return;
        }
    }
    plan.solves = -plan.solves;
    x.clone_from(&plan.repaired);
}

pub fn fit(
    p: usize,
    order: &[usize],
    extra: Option<usize>,
    directed: bool,
    ssp: bool,
    draw: impl FnMut(usize, usize) -> u8,
) -> Plan {
    let mut plan = Plan::default();
    let rows = collect(p, order, extra, directed, draw, &mut plan);
    finite(&rows, p, &mut plan);
    if ssp {
        improve(&rows, p, &mut plan);
    }
    plan
}

#[cfg(test)]
#[path = "planner.rs"]
mod planner;
