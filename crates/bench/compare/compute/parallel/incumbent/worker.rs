// Build after the verified traversal with build.py. Keep the original DFS loop unchanged.

const AXIS: usize = 0;
const WARM: usize = 1;
const PASS: usize = 2;
const DENSITY: usize = 3;
const JOINT: usize = 4;
const DIRECT: usize = 5;
const FLOOR: usize = 6;
const LIMITS: [usize; 12] = [0, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, usize::MAX];
const BLOCK: usize = 8;

type Columns = [[u8; 18]; 2];

#[derive(Default)]
struct Extra {
    // Reservation attempts and failures, repair attempts and failures, ordering comparisons, and total proposals.
    stats: [i64; 6],
}

// Keep the first strictly positive maximizing action during the existing Axis suffix scan.
fn marked<const N: usize>(plan: &Plan, prices: [Pair; N], choices: &mut Columns) -> Vec<[i64; N]> {
    assert_eq!(N, 3);
    let n = plan.stages.len();
    let mut sums = vec![[0; N]; n + 1];
    for t in (0..n).rev() {
        let mut step = [0; N];
        for (a, job) in plan.stages[t].iter().enumerate() {
            step[0] = step[0].max(UNIT * job.reward);
            for (j, ids) in choices.iter_mut().enumerate() {
                let gain = UNIT * job.reward - dot(prices[j + 1], job.cost);
                if gain > step[j + 1] {
                    step[j + 1] = gain;
                    ids[t] = a as u8;
                }
            }
        }
        sums[t] = std::array::from_fn(|k| step[k] + sums[t + 1][k]);
    }
    sums
}

fn pass(plan: &Plan, j: usize, ids: &mut [u8]) {
    let metric = |job: &Job| {
        if j == 0 {
            job.reward
        } else {
            -job.cost[0] - job.cost[1]
        }
    };
    let mut total = 0;
    for (id, row) in ids.iter_mut().zip(&plan.stages) {
        *id = if row.len() == 3 && metric(&row[2]) > metric(&row[1]) {
            2
        } else {
            1
        };
        total += metric(&row[*id as usize]);
    }
    let n = plan.stages.len() as i64;
    for (id, row) in ids.iter_mut().zip(&plan.stages) {
        if n * metric(&row[*id as usize]) < total {
            *id = 0;
        }
    }
}

fn density(plan: &Plan, j: usize, ids: &mut [u8], stages: &mut [usize], extra: &mut Extra) {
    let higher = |a: &Job, b: &Job| a.reward * b.cost[j] > b.reward * a.cost[j];
    for (id, row) in ids.iter_mut().zip(&plan.stages) {
        *id = if row.len() == 3 && higher(&row[2], &row[1]) {
            2
        } else {
            1
        };
    }
    let job = |t: usize| &plan.stages[t][ids[t] as usize];
    for i in 1..stages.len() {
        for k in (1..=i).rev() {
            extra.stats[4] += 1;
            if !higher(job(stages[k]), job(stages[k - 1])) {
                break;
            }
            stages.swap(k, k - 1);
        }
    }
}

fn candidate(
    plan: &Plan,
    order: &[[usize; 3]],
    ids: &[u8],
    stages: &[usize],
    extra: &mut Extra,
) -> (i64, i64) {
    let mut left = plan.limit;
    let mut path = [0u8; 18];
    let mut gain = 0;
    let mut accept = |t: usize, a: usize, at: usize| {
        extra.stats[at] += 1;
        let job = &plan.stages[t][a];
        if job.cost[0] > left[0] || job.cost[1] > left[1] {
            extra.stats[at + 1] += 1;
            return false;
        }
        left[0] -= job.cost[0];
        left[1] -= job.cost[1];
        gain += job.reward;
        true
    };
    for &t in stages {
        if ids[t] != 0 && accept(t, ids[t] as usize, 0) {
            path[t] = ids[t];
        }
    }
    let mut key = 0;
    for (t, row) in plan.stages.iter().enumerate() {
        if path[t] == 0 {
            for &a in &order[t][..row.len()] {
                if a != 0 && a != ids[t] as usize && accept(t, a, 2) {
                    path[t] = a as u8;
                    break;
                }
            }
        }
        key = key * 3 + i64::from(path[t]);
    }
    (gain, key)
}

fn improve(
    plan: &Plan,
    rule: usize,
    order: &[[usize; 3]],
    choices: &mut Columns,
    best: &mut (i64, i64),
    extra: &mut Extra,
) {
    let methods: &[usize] = match rule {
        WARM => &[WARM],
        PASS => &[PASS],
        DENSITY => &[DENSITY],
        DIRECT => &[PASS, DENSITY],
        _ => &[],
    };
    for &method in methods {
        for (j, ids) in choices.iter_mut().enumerate() {
            let mut all: [usize; 18] = std::array::from_fn(|i| i);
            let stages = &mut all[..order.len()];
            if method == PASS {
                pass(plan, j, ids);
            } else if method == DENSITY {
                density(plan, j, ids, stages, extra);
            }
            let (gain, path) = candidate(plan, order, ids, stages, extra);
            extra.stats[5] += 1;
            if gain > best.0 || (gain == best.0 && path < best.1) {
                *best = (gain, path);
            }
        }
    }
}

fn run(plan: &Plan, code: usize, hint: Option<(i64, i64)>) -> Vec<i64> {
    let rule = code / 16;
    let budget = LIMITS[code % 16];
    assert_eq!(rule == FLOOR, hint.is_some());
    if rule == DIRECT {
        assert_eq!(budget, 0);
        return search(plan, [0, 0], 0, [[0, 0]], budget, rule, None);
    }
    assert!(matches!(rule, AXIS | WARM | PASS | DENSITY | JOINT | FLOOR));
    let (p, trials) = price::choose(plan, price::AXIS, 0);
    let [a, b] = p;
    if rule == JOINT {
        let (joint, steps) = price::choose(plan, price::ITERATE, 0);
        return search(
            plan,
            p,
            trials + steps,
            [[0, 0], [a, 0], [0, b], joint],
            budget,
            rule,
            None,
        );
    }
    search(
        plan,
        p,
        trials,
        [[0, 0], [a, 0], [0, b]],
        budget,
        rule,
        hint,
    )
}

fn output(out: &mut impl Write, id: i64, code: usize, elapsed: u128, record: &[i64]) {
    write!(out, "{id} {code} {elapsed}").unwrap();
    for value in record {
        write!(out, " {value}").unwrap();
    }
    writeln!(out).unwrap();
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let text = line.unwrap();
        let mut fields = text
            .split_ascii_whitespace()
            .map(|s| s.parse::<i64>().unwrap());
        let id = fields.next().unwrap();
        let plan = Plan::read(&mut fields);
        for code in fields {
            let key = code as usize;
            let now = Instant::now();
            let solve = || black_box(run(black_box(&plan), black_box(key), None));
            let mut result = solve();
            for _ in 1..BLOCK {
                result = solve();
            }
            let elapsed = now.elapsed().as_nanos();
            output(&mut out, id, key, elapsed, &result);
        }
        // Compute the optimum only after all deployable runs.
        let now = Instant::now();
        let optimum = exact(&plan);
        output(&mut out, id, 112, now.elapsed().as_nanos(), &optimum);
        let now = Instant::now();
        let floor = run(&plan, 107, Some((optimum[4], optimum[5])));
        output(&mut out, id, 107, now.elapsed().as_nanos(), &floor);
    }
}
