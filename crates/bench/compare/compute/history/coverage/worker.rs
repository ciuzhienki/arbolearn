// The build helper imports the masked loss, simulator, planner, and action rules.
use std::collections::VecDeque;

type Batch = [[task::Sample; 3]; TRAIN];
const BUDGETS: [usize; 2] = [336, 672];
const CUTS: [usize; 5] = [112, 168, 224, 336, 672];

#[derive(Clone)]
struct Bootstrap {
    masks: [u8; TRAIN],
    restrict: bool,
    queries: u32,
    unsupported: u32,
}

impl Bootstrap {
    fn new(order: &[u8], visible: usize, restrict: bool) -> Self {
        assert_eq!(order.len(), 90);
        let masks = std::array::from_fn(|i| {
            order[3 * i..3 * i + visible]
                .iter()
                .fold(0, |bits, a| bits | (1 << a))
        });
        Self {
            masks,
            restrict,
            queries: 0,
            unsupported: 0,
        }
    }
    fn select(&mut self, next: usize, q: task::Row, best: usize) -> usize {
        assert!(q.iter().all(|value| value.is_finite()));
        let bits = self.masks[next];
        self.queries += 1;
        let masked = std::array::from_fn(|a| {
            if bits & (1 << a) != 0 {
                q[a]
            } else {
                f64::NEG_INFINITY
            }
        });
        let observed = greedy(masked) as usize;
        assert!(bits & (1 << observed) != 0);
        if bits == 7 {
            assert_eq!(observed, best);
        }
        self.unsupported += u32::from(observed != best);
        if self.restrict { observed } else { best }
    }
}

struct Tape {
    slots: [Vec<Batch>; 3],
    order: [u8; 90],
    blind: bool,
    witness: bool,
    offset: usize,
}

impl Tape {
    fn new(args: &[u64], ns: &mut Vec<u128>) -> Self {
        let xs = task::support(args[2]);
        task::ANCHORS.set(xs).unwrap();
        // The simulator never receives the separate development label seed.
        let seeds = [args[0], args[1], args[2], args[3], 0];
        let mut order = [0; 90];
        let slots = std::array::from_fn(|rank| {
            let m = rank + 1;
            let mut elapsed = 0;
            let generator = timed(&mut elapsed, || {
                sampling::Generator::new(xs, seeds, m, args[4] == 1, false)
            });
            let mut layout = Vec::new();
            generator.describe(&mut layout);
            if rank == 0 {
                order.copy_from_slice(&layout[5..]);
            }
            assert_eq!(&layout[5..], order);
            let mut entries = Vec::with_capacity(672 / m);
            let mut totals = [0u128; 5];
            for i in 0..672 / m {
                timed(&mut elapsed, || {
                    entries.push(generator.sample(i * m + rank))
                });
                if let Some(k) = CUTS.iter().position(|&n| n == i + 1) {
                    totals[k] = elapsed;
                }
            }
            ns.extend(totals);
            entries
        });
        Self {
            slots,
            order,
            blind: args[5] != 0,
            witness: args[6] != 0,
            offset: (args[2] >> 1) as usize,
        }
    }
    fn batch(&self, m: usize, step: usize) -> &Batch {
        &self.slots[step % m][step / m]
    }
    fn table(&self, m: usize, n: usize, out: &mut Vec<u8>, ns: &mut Vec<u128>) {
        let xs = *task::ANCHORS.get().unwrap();
        let mut costs = [0u128; 10];
        let mut data = [(0., 0, 0); 90];
        timed(&mut costs[0], || {
            for step in 0..n {
                sampling::accumulate(&mut data, self.batch(m, step));
            }
        });
        for (r, k, n) in data {
            out.extend(r.to_le_bytes());
            out.extend(k.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        let model = timed(&mut costs[1], || planning::complete(xs, &data));
        let pool = timed(&mut costs[2], || planning::pool(&data));
        let plans = planning::Plans::new(xs, &pool, &model, &mut costs[3..6]);
        timed(&mut costs[6], || {
            for k in 0..3 {
                for i in 0..TRAIN {
                    out.push(plans.act(k, i, xs[i / 6], false));
                }
            }
        });
        if self.blind {
            let mut actions = [[0u8; TEST]; 3];
            for i in 0..3 {
                let k = (i + self.offset) % 3;
                actions[k] = timed(&mut costs[7 + k], || {
                    std::array::from_fn(|j| plans.act(k, j, task::midpoint(j), true))
                });
            }
            out.extend(actions.into_iter().flatten());
        }
        ns.extend(costs);
    }
}

#[derive(Clone)]
struct Rolling {
    learner: Learner,
    rule: Bootstrap,
    last: VecDeque<Model>,
    train_ns: u128,
    copy_ns: u128,
}

impl Rolling {
    fn new(seed: u64, rule: Bootstrap) -> Self {
        let mut train_ns = 0;
        let learner = timed(&mut train_ns, || Learner::new(seed, loss::Loss::Masked));
        Self {
            learner,
            rule,
            last: VecDeque::with_capacity(4),
            train_ns,
            copy_ns: 0,
        }
    }
    fn advance(&mut self, batch: &Batch) {
        timed(&mut self.train_ns, || {
            self.learner.advance(&mut self.rule, batch)
        });
        if self.learner.step.is_multiple_of(28) {
            timed(&mut self.copy_ns, || {
                if self.last.len() == 4 {
                    self.last.pop_front();
                }
                self.last.push_back(self.learner.online);
            });
        }
    }
}

#[derive(Clone)]
struct Reads {
    t: usize,
    averages: [Average; 7],
    times: [u128; 7],
    witness: Vec<Model>,
}

impl Reads {
    fn new(t: usize) -> Self {
        Self {
            t,
            averages: RULES.map(|r| Average::new(r, 9)),
            times: [0; 7],
            witness: Vec::new(),
        }
    }
    fn observe(&mut self, fit: &Rolling, audit: bool) {
        let step = fit.learner.step;
        if step < self.t / 3 || step > self.t || !step.is_multiple_of(self.t / 12) {
            return;
        }
        assert!(step.is_multiple_of(28));
        for (ns, avg) in self.times.iter_mut().zip(&mut self.averages) {
            timed(ns, || avg.push(&fit.learner.online, &[])).unwrap();
        }
        if audit {
            self.witness.push(fit.learner.online);
        }
    }
}

struct Record {
    out: Vec<u8>,
    ns: [u128; 21],
}

fn measure(tape: &Tape, fit: &Rolling, read: Option<&Reads>, unique: usize, fork: u128) -> Record {
    let mut ns = [0u128; 21];
    let mut out = Vec::new();
    let step = fit.learner.step;
    assert_eq!(fit.rule.queries, (20 * step) as u32);
    assert_eq!(fit.last.len(), 4);
    assert_eq!(fit.last.back(), Some(&fit.learner.online));
    out.extend((step as u16).to_le_bytes());
    out.extend((unique as u16).to_le_bytes());
    out.extend(fit.rule.queries.to_le_bytes());
    out.extend(fit.rule.unsupported.to_le_bytes());
    ns[..3].copy_from_slice(&[fit.train_ns, fit.copy_ns, fork]);
    let recent: Model = timed(&mut ns[3], || {
        let mut avg = Average::new(Rule::Uniform, 4);
        for model in &fit.last {
            avg.push(model, &[]).unwrap();
        }
        avg.weights().unwrap().try_into().unwrap()
    });
    let mut models: Vec<&Model> = Vec::new();
    if let Some(h) = read {
        assert_eq!(step, h.t);
        ns[4..11].copy_from_slice(&h.times);
        for avg in &h.averages {
            models.push(avg.weights().unwrap().try_into().unwrap());
        }
    }
    models.extend([&fit.learner.online, &recent]);
    let n = models.len();
    let mut ties = vec![0u8; n];
    let observed: Vec<[u8; TRAIN]> = timed(&mut ns[11], || {
        models
            .iter()
            .enumerate()
            .map(|(k, model)| std::array::from_fn(|i| choose(scores(model, i), &mut ties[k])))
            .collect()
    });
    out.extend(observed.iter().flatten());
    out.extend(ties);
    if tape.blind {
        let mut queries = vec![[0u8; TEST]; n];
        let mut q = vec![[[0f32; 3]; TEST]; n];
        let mut counts = vec![0u8; n];
        for k in 0..n {
            let j = (tape.offset + k) % n;
            queries[j] = timed(&mut ns[21 - n + j], || {
                q[j] = std::array::from_fn(|i| scores(models[j], TRAIN + i));
                q[j].map(|v| choose(v, &mut counts[j]))
            });
        }
        out.extend(queries.into_iter().flatten());
        out.extend(counts);
        if tape.witness {
            for value in q.into_iter().flatten().flatten() {
                out.extend(value.to_le_bytes());
            }
        }
    }
    if tape.witness {
        if let Some(h) = read {
            assert_eq!(h.witness.len(), 9);
            for value in h.witness.iter().flatten() {
                out.extend(value.to_le_bytes());
            }
        }
        for value in fit.last.iter().flatten() {
            out.extend(value.to_le_bytes());
        }
    }
    Record { out, ns }
}

fn repeat(step: usize, prefix: usize, second: bool, m: usize) -> usize {
    assert!(step >= prefix && m < 3);
    let shift = if second && m == 2 { prefix / 2 } else { 0 };
    (step + shift) % prefix
}

fn train(
    tape: &Tape,
    m: usize,
    restrict: bool,
    seed: u64,
    second: bool,
    out: &mut Vec<u8>,
    ns: &mut Vec<u128>,
) {
    let mut fit = Rolling::new(seed, Bootstrap::new(&tape.order, m, restrict));
    let mut histories = BUDGETS.map(Reads::new);
    let mut records: [Vec<Record>; 2] = std::array::from_fn(|_| Vec::new());
    for step in 0..672 {
        fit.advance(tape.batch(m, step));
        for (k, h) in histories.iter_mut().enumerate() {
            h.observe(&fit, tape.witness);
            let prefix = m * h.t / 3;
            if m < 3 && fit.learner.step == prefix {
                let short = measure(tape, &fit, None, prefix, 0);
                let mut clone = 0;
                let (mut branch, mut history) = timed(&mut clone, || (fit.clone(), h.clone()));
                for j in prefix..h.t {
                    branch.advance(tape.batch(m, repeat(j, prefix, second, m)));
                    history.observe(&branch, tape.witness);
                }
                records[k].push(measure(tape, &branch, Some(&history), prefix, clone));
                records[k].push(short);
            }
            if fit.learner.step == h.t {
                records[k].insert(0, measure(tape, &fit, Some(h), h.t, 0));
            }
        }
    }
    for row in records.into_iter().flatten() {
        out.extend(row.out);
        ns.extend(row.ns);
    }
}

fn main() -> io::Result<()> {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(args.len(), 8);
    assert!(args[4..].iter().all(|&x| x < 2));
    assert!((0..4).all(|i| !args[..i].contains(&args[i])));
    let mut out = b"COV\x01".to_vec();
    for arg in &args {
        out.extend(arg.to_le_bytes());
    }
    let mut ns = Vec::new();
    let tape = Tape::new(&args, &mut ns);
    out.extend(tape.order);
    for m in [3, 2, 1] {
        for t in BUDGETS {
            tape.table(m, t, &mut out, &mut ns);
            if m < 3 {
                tape.table(m, m * t / 3, &mut out, &mut ns);
            }
        }
    }
    for m in [3, 2, 1] {
        train(&tape, m, false, args[1], args[7] == 1, &mut out, &mut ns);
        if m < 3 {
            train(&tape, m, true, args[1], args[7] == 1, &mut out, &mut ns);
        }
    }
    assert_eq!(ns.len(), 661);
    let mut stderr = io::stderr().lock();
    writeln!(stderr, "{} {}", size_of::<Batch>(), size_of::<Table>())?;
    for value in ns {
        writeln!(stderr, "{value}")?;
    }
    io::stdout().lock().write_all(&out)
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../learn.rs"]
mod previous;

#[test]
fn reference_updates() {
    let tape = Tape::new(&[55, 13, 29, 37, 1, 0, 0, 1], &mut Vec::new());
    for m in 1..=3 {
        let mut reference = previous::Learner::new(13, loss::Loss::Masked);
        let mut all = Rolling::new(13, Bootstrap::new(&tape.order, m, false));
        let mut seen = Rolling::new(13, Bootstrap::new(&tape.order, m, true));
        let genr = sampling::Generator::new(task::support(29), [55, 13, 29, 37, 0], m, true, false);
        for i in 0..672 {
            let original = genr.sample(i);
            let actual = tape.batch(m, i);
            for (a, b) in actual.iter().flatten().zip(original.iter().flatten()) {
                assert_eq!((a.reward, a.next), (b.reward, b.next));
            }
            reference.advance(&original);
            all.advance(actual);
            seen.advance(actual);
            assert_eq!(reference.online, all.learner.online);
            if m == 3 {
                assert_eq!(all.learner, seen.learner);
            }
        }
        assert_eq!(all.rule.queries, 672 * 20);
        assert_eq!(seen.rule.queries, 672 * 20);
        assert_eq!(all.rule.unsupported == 0, m == 3);
    }
}

#[test]
fn reads_on_successor_mask_only() {
    let order: Vec<u8> = (0..30)
        .flat_map(|i| if i == 8 { [2, 1, 0] } else { [0, 1, 2] })
        .collect();
    let mut seen = Bootstrap::new(&order, 2, true);
    assert_eq!(seen.select(8, [2., 1., 1.], 0), 1);
    assert_eq!(seen.select(7, [2., 1., 1.], 0), 0);
    assert_eq!(seen.unsupported, 1);
    let mut all = Bootstrap::new(&order, 2, false);
    assert_eq!(all.select(8, [2., 1., 1.], 0), 0);
    assert_eq!(all.unsupported, 1);
}

#[test]
fn half_replays_balance_exactly() {
    for t in BUDGETS {
        for m in 1..3 {
            let end = t * m / 3;
            let mut views = vec![0; end];
            for second in [true, false] {
                for step in end..t {
                    let idx = repeat(step, end, second, m);
                    assert_eq!(step % m, idx % m);
                    views[idx] += 1;
                }
            }
            assert!(views.iter().all(|&v| v == if m == 1 { 4 } else { 1 }));
        }
    }
}
