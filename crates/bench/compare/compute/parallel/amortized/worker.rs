//! Single-threaded deterministic allocation searches. Only elapsed nanoseconds vary.

mod price;
#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

type Pair = [i64; 2];
const UNIT: i64 = 256;
const LIMITS: [usize; 3] = [32, 256, usize::MAX];
const DIGITS: [i64; 18] = {
    let mut digits = [1; 18];
    let mut i = 1;
    while i < digits.len() {
        digits[i] = 3 * digits[i - 1];
        i += 1;
    }
    digits
};

fn dot(x: Pair, y: Pair) -> i64 {
    x[0] * y[0] + x[1] * y[1]
}

struct Job {
    reward: i64,
    cost: Pair,
}

struct Plan {
    limit: Pair,
    stages: Vec<Vec<Job>>,
}

impl Plan {
    fn read(input: &mut impl Iterator<Item = i64>) -> Self {
        let mut next = || input.next().unwrap();
        let (n, m) = (next(), next());
        assert!((1..=18).contains(&n) && (1..=2).contains(&m));
        let limit = [next(), next()];
        assert!(limit.iter().all(|b| (0..=720).contains(b)));
        let mut stages = Vec::new();
        for _ in 0..n {
            let mut row = vec![Job {
                reward: 0,
                cost: [0, 0],
            }];
            for _ in 0..m {
                let reward = next();
                let cost = [next(), next()];
                assert!((1..=100).contains(&reward));
                assert!(cost.iter().all(|x| (1..=40).contains(x)));
                row.push(Job { reward, cost });
            }
            stages.push(row);
        }
        Self { limit, stages }
    }
}

#[derive(Clone, Copy)]
struct Node {
    t: usize,
    left: Pair,
    gain: i64,
    path: i64,
}

impl Node {
    fn root(plan: &Plan) -> Self {
        Self {
            t: 0,
            left: plan.limit,
            gain: 0,
            path: 0,
        }
    }

    fn take(self, job: &Job, a: usize) -> Option<Self> {
        let left = [self.left[0] - job.cost[0], self.left[1] - job.cost[1]];
        (left[0] >= 0 && left[1] >= 0).then(|| Self {
            t: self.t + 1,
            left,
            gain: self.gain + job.reward,
            path: self.path * 3 + a as i64,
        })
    }
}

#[derive(Default)]
struct Work {
    entered: i64,
    cuts: i64,
    leaves: i64,
    pending: i64,
    peak: usize,
    checks: i64,
    failures: i64,
    greedy: i64,
    comparisons: i64,
    hits: i64,
}

impl Work {
    fn report(
        self,
        prices: Pair,
        scans: usize,
        raw: i64,
        best: (i64, i64),
        upper: i64,
    ) -> Vec<i64> {
        vec![
            prices[0],
            prices[1],
            scans as i64,
            raw,
            best.0,
            best.1,
            upper,
            self.entered,
            self.cuts,
            self.leaves,
            self.pending,
            self.peak as i64,
            self.checks,
            self.failures,
            self.greedy,
            self.comparisons,
            self.hits,
        ]
    }
}

fn initial(plan: &Plan, work: &mut Work) -> (Vec<[usize; 3]>, Node) {
    let mut first = Node::root(plan);
    let mut order = Vec::with_capacity(plan.stages.len());
    for row in &plan.stages {
        let mut ids = [0, 1, 2];
        for i in 1..row.len() {
            for j in (1..=i).rev() {
                work.comparisons += 1;
                if row[ids[j]].reward <= row[ids[j - 1]].reward {
                    break;
                }
                ids.swap(j, j - 1);
            }
        }
        for &a in &ids[..row.len()] {
            work.greedy += 1;
            if let Some(child) = first.take(&row[a], a) {
                first = child;
                break;
            }
        }
        order.push(ids);
    }
    (order, first)
}

// N is one for the free bound, two with a joint price, and three with two separate axis prices.
fn remaining<const N: usize>(plan: &Plan, prices: [Pair; N]) -> Vec<[i64; N]> {
    let n = plan.stages.len();
    let mut sums = vec![[0; N]; n + 1];
    for t in (0..n).rev() {
        let mut step = [0; N];
        for item in &plan.stages[t] {
            step[0] = step[0].max(UNIT * item.reward);
            for k in 1..N {
                step[k] = step[k].max(UNIT * item.reward - dot(prices[k], item.cost));
            }
        }
        sums[t] = std::array::from_fn(|k| step[k] + sums[t + 1][k]);
    }
    sums
}

fn search<const N: usize>(
    plan: &Plan,
    price: Pair,
    scans: usize,
    prices: [Pair; N],
    budget: usize,
) -> Vec<i64> {
    let sums = remaining(plan, prices);
    let raw = (1..N)
        .map(|k| sums[0][k] + dot(prices[k], plan.limit))
        .min()
        .unwrap_or(sums[0][0]);
    let bound = |node: &Node| {
        let row = &sums[node.t];
        let mut slack = row[0];
        for k in 1..N {
            slack = slack.min(row[k] + dot(prices[k], node.left));
        }
        node.gain + slack / UNIT
    };
    let mut work = Work {
        peak: 1,
        ..Work::default()
    };
    let (order, initial) = initial(plan, &mut work);
    let mut best = (initial.gain, initial.path);
    let mut stack = vec![Node::root(plan)];
    for _ in 0..budget {
        let Some(node) = stack.pop() else {
            break;
        };
        work.entered += 1;
        if bound(&node) < best.0 {
            work.cuts += 1;
        } else if node.t == plan.stages.len() {
            work.leaves += 1;
            if node.gain > best.0 || (node.gain == best.0 && node.path < best.1) {
                best = (node.gain, node.path);
            }
        } else {
            let row = &plan.stages[node.t];
            for &a in order[node.t][..row.len()].iter().rev() {
                work.checks += 1;
                if let Some(next) = node.take(&row[a], a) {
                    stack.push(next);
                } else {
                    work.failures += 1;
                }
            }
            work.peak = work.peak.max(stack.len());
        }
    }
    work.pending = stack.len() as i64;
    let upper = stack.iter().map(bound).fold(best.0, i64::max);
    work.report(price, scans, raw, best, upper)
}

fn exact(plan: &Plan) -> Vec<i64> {
    fn solve(
        plan: &Plan,
        t: usize,
        left: Pair,
        memo: &mut HashMap<(usize, Pair), (i64, i64)>,
        work: &mut Work,
    ) -> (i64, i64) {
        if t == plan.stages.len() {
            work.leaves += 1;
            return (0, 0);
        }
        if let Some(&answer) = memo.get(&(t, left)) {
            work.hits += 1;
            return answer;
        }
        work.entered += 1;
        let mut best = (-1, 0);
        for (a, job) in plan.stages[t].iter().enumerate() {
            work.checks += 1;
            let after = [left[0] - job.cost[0], left[1] - job.cost[1]];
            if after[0] < 0 || after[1] < 0 {
                work.failures += 1;
                continue;
            }
            let (gain, path) = solve(plan, t + 1, after, memo, work);
            if gain + job.reward > best.0 {
                let digit = DIGITS[plan.stages.len() - t - 1];
                best = (gain + job.reward, path + a as i64 * digit);
            }
        }
        memo.insert((t, left), best);
        best
    }
    let mut work = Work::default();
    let best = solve(plan, 0, plan.limit, &mut HashMap::new(), &mut work);
    work.report([0, 0], 0, -1, best, best.0)
}

fn half_layer(plan: &Plan) -> (Vec<Node>, i64) {
    let (_, first) = initial(plan, &mut Work::default());
    let depth = plan.stages.len() / 2;
    let mut front = vec![Node::root(plan)];
    for row in &plan.stages[..depth] {
        let mut next = Vec::new();
        for parent in front {
            for (a, item) in row.iter().enumerate() {
                if let Some(child) = parent.take(item, a) {
                    next.push(child);
                }
            }
        }
        front = next;
    }
    let free = remaining(plan, [[0, 0]])[depth][0];
    front.retain(|node| node.gain + free / UNIT >= first.gain);
    (front, first.gain)
}

fn fit_scores(plan: &Plan, method: usize, revision: bool) -> Vec<i64> {
    let f = price::Features::new(plan);
    let (front, baseline) = if revision {
        half_layer(plan)
    } else {
        (Vec::new(), 0)
    };
    let mut result = Vec::with_capacity(730);
    result.push(if revision { front.len() as i64 } else { -1 });
    for k in 0..729 {
        let p = f.predict(method, k);
        let score = if revision {
            let depth = plan.stages.len() / 2;
            let rest = remaining(plan, [[0, 0], p])[depth][1];
            front
                .iter()
                .filter(|n| n.gain + (rest + dot(p, n.left)) / UNIT < baseline)
                .count() as i64
        } else {
            price::dual(plan, p)
        };
        result.push(score);
    }
    result
}

fn run(plan: &Plan, code: usize, k: usize) -> Vec<i64> {
    assert!(code < 34 && k < 729);
    // The transfer panel can retain F and P from the first fit as separate controls.
    let code = if code >= 28 { code - 22 } else { code };
    if code >= 22 {
        return fit_scores(plan, price::F + (code - 22) % 3, code >= 25);
    }
    if code == 21 {
        return exact(plan);
    }
    let budget = LIMITS[code % 3];
    let method = code / 3;
    let (pair, scans) = price::choose(plan, method, k);
    match method {
        0 => search(plan, pair, scans, [[0, 0]], budget),
        price::AXIS => search(
            plan,
            pair,
            scans,
            [[0, 0], [pair[0], 0], [0, pair[1]]],
            budget,
        ),
        _ => search(plan, pair, scans, [[0, 0], pair], budget),
    }
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line
            .split_ascii_whitespace()
            .map(|s| s.parse::<i64>().unwrap());
        let id = fields.next().unwrap();
        let plan = Plan::read(&mut fields);
        while let Some(code) = fields.next() {
            let k = fields.next().unwrap();
            let start = Instant::now();
            let result = black_box(run(black_box(&plan), code as usize, k as usize));
            let elapsed = start.elapsed().as_nanos();
            write!(out, "{id} {code} {k} {elapsed}").unwrap();
            for field in result {
                write!(out, " {field}").unwrap();
            }
            writeln!(out).unwrap();
        }
    }
}
