// The build helper prepends the unchanged imports and definitions of the holdout worker.
// The only new training operation is observing the same trajectory on different grids.
const R: usize = 0;
const M: usize = 1;
const A: usize = 2;

fn grid(t: usize, end: usize, index: usize) -> [usize; 9] {
    let offset = match t {
        336 => [0, -7, 14, 7, 0, -7, -14, 7, 0],
        672 => [0, -14, 0, 14, 0, -14, 0, 14, 0],
        _ => panic!("unregistered budget"),
    };
    assert!(end == t || end == 3 * t / 4);
    std::array::from_fn(|j| {
        let width = if index == R { t / 16 } else { t / 12 };
        let aligned = end - (8 - j) * width;
        match index {
            R | A => aligned,
            M => aligned.checked_add_signed(offset[j]).unwrap(),
            _ => panic!("unregistered grid"),
        }
    })
}

struct Reads {
    steps: [usize; 9],
    count: usize,
    history: History,
}

impl Reads {
    fn new(t: usize, end: usize, index: usize) -> Self {
        Self {
            steps: grid(t, end, index),
            count: 0,
            // The previous observer accepts consecutive ordinal slots 4 through 12 at end=12.
            history: History::new(12),
        }
    }

    fn update(&mut self, learner: &Learner, audit: bool) {
        if self.steps.get(self.count) == Some(&learner.step) {
            self.history.observe(4 + self.count, &learner.online, audit);
            self.count += 1;
        }
    }

    fn emit(&mut self, blind: bool, offset: usize, out: &mut Vec<u8>) -> [Policy; 7] {
        assert_eq!(self.count, 9);
        for i in self.steps {
            out.extend((i as u16).to_le_bytes());
        }
        self.history.emit(blind, offset, out)
    }
}

fn report(choice: &(u8, [f64; 7]), out: &mut Vec<u8>) {
    out.push(choice.0);
    for score in choice.1 {
        out.extend(score.to_le_bytes());
    }
}

fn main() -> io::Result<()> {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    let &[x, v, initial, layout, task_id, blind, audit, ref fixed @ ..] = args.as_slice() else {
        panic!("worker arguments")
    };
    assert!(
        (0..4).all(|i| !args[..i].contains(&args[i]))
            && task_id < 2
            && blind < 2
            && audit < 2
            && fixed.len() == 4
            && fixed.iter().all(|&j| j < 7)
    );
    let xs = task::support(layout);
    task::ANCHORS.set(xs).unwrap();
    let mut out = b"PHS\x01".to_vec();
    for arg in &args {
        out.extend(arg.to_le_bytes());
    }
    let mut windows = [336, 672].map(|t| {
        std::array::from_fn::<_, 6, _>(|h| Reads::new(t, if h < 3 { 3 * t / 4 } else { t }, h % 3))
    });
    let (mut prefix, mut hold) = ([(0., 0u16); 90], [(0., 0u16); 90]);
    let mut subset = [(0., 0u16); 90];
    let mut costs = [0u128; 7];
    let mut train = timed(&mut costs[2], || Learner::new(initial, loss::LOSSES[0]));
    let mut extra: Vec<Batch> = Vec::with_capacity(168);
    let mut times = Vec::new();
    let offset = ((layout >> 1) % 7) as usize;
    for step in 1..=504 {
        let row = timed(&mut costs[0], || task::batch(task_id == 1, x, step - 1));
        timed(&mut costs[3], || accumulate(&mut prefix, &row));
        if step.is_multiple_of(3) {
            timed(&mut costs[6], || accumulate(&mut subset, &row));
        }
        timed(&mut costs[2], || train.advance(&row));
        for grid in windows[usize::from(step > 252)..].iter_mut().flatten() {
            grid.update(&train, audit == 1);
        }
        if !step.is_multiple_of(252) {
            continue;
        }
        let i = step / 252 - 1;
        let branch = &mut windows[i];
        let mut ns = [0u128; 12];
        let n_v = step / 3;
        let before = [R, A].map(|g| branch[3 + g].history.times);
        let nr = branch[R].emit(blind == 1, offset, &mut out);
        for g in [M, A] {
            branch[g].emit(blind == 1, offset, &mut out);
        }
        for j in extra.len()..n_v {
            let row = timed(&mut costs[1], || task::batch(task_id == 1, v, j));
            timed(&mut costs[4], || accumulate(&mut hold, &row));
            timed(&mut costs[5], || extra.push(row));
        }
        // No early choice has access to later models, unseen rewards or test policies.
        let anchor = fixed[2 * i] as usize;
        let h = timed(&mut ns[0], || rank(&nr, &hold, n_v, anchor));
        let early = timed(&mut ns[1], || rank(&nr, &prefix, step, anchor));
        let matched = timed(&mut ns[10], || rank(&nr, &subset, n_v, anchor));
        let mut full = timed(&mut ns[2], || train.clone());
        for row in &extra {
            timed(&mut ns[3], || full.advance(row));
            for grid in &mut branch[3..] {
                grid.update(&full, audit == 1);
            }
        }
        assert_eq!(full.step, step + n_v);
        for g in [R, M] {
            branch[3 + g].emit(blind == 1, offset, &mut out);
        }
        let ta = branch[3 + A].emit(blind == 1, offset, &mut out);
        let pooled = timed(&mut ns[4], || {
            std::array::from_fn(|j| (prefix[j].0 + hold[j].0, prefix[j].1 + hold[j].1))
        });
        let reuse = timed(&mut ns[5], || {
            rank(&ta, &pooled, full.step, fixed[2 * i + 1] as usize)
        });
        let late = timed(&mut ns[11], || {
            rank(&ta, &hold, n_v, fixed[2 * i + 1] as usize)
        });
        for data in [&prefix, &subset, &hold] {
            for &(reward, next) in data {
                out.extend(reward.to_le_bytes());
                out.extend(next.to_le_bytes());
            }
        }
        for choice in [&h, &early, &reuse, &matched, &late] {
            report(choice, &mut out);
        }
        if blind == 1 {
            tables(
                xs,
                &pooled,
                full.step,
                (layout >> 1) as usize,
                &mut ns[6..10],
                &mut out,
            );
        }
        times.extend(costs);
        times.extend(ns);
        for g in branch.iter() {
            times.extend(g.history.times);
        }
        for (grid, choice, j) in [(A, h.0, 1), (R, h.0, 0), (A, early.0, 1), (A, matched.0, 1)] {
            let costs = branch[3 + grid].history.times;
            let k = choice as usize;
            let needed = before[j][..7].iter().sum::<u128>() + costs[k] - before[j][k];
            times.extend([needed, costs[8 + k]]);
        }
        times.push(branch[R].history.times[8 + h.0 as usize]);
        times.push(branch[3 + A].history.times[8 + reuse.0 as usize]);
        times.push(branch[3 + A].history.times[8 + late.0 as usize]);
    }
    eprintln!("{} {}", size_of::<Table>(), size_of::<Batch>());
    for value in times {
        eprintln!("{value}");
    }
    io::stdout().lock().write_all(&out)
}

#[test]
fn ages_and_phases_match() {
    for t in [336, 672] {
        let n = 3 * t / 4;
        for e in [n, t] {
            let [r, m, a] = [R, M, A].map(|g| grid(t, e, g));
            for g in [r, m, a] {
                assert!(g[0] > 0 && g[8] == e && g.windows(2).all(|v| v[0] < v[1]));
            }
            assert_eq!(r.map(|i| i % 28), m.map(|i| i % 28));
            assert_eq!(a.map(|i| i % 28), [0; 9]);
            assert_eq!((a[0], a[8]), (m[0], m[8]));
            assert_eq!(a.iter().sum::<usize>(), m.iter().sum::<usize>());
            assert_eq!(
                r.iter().filter(|&&i| i % 28 == 0).count(),
                if t == 336 { 3 } else { 5 }
            );
        }
        for g in [R, M, A] {
            assert_eq!(grid(t, n, g).map(|i| n - i), grid(t, t, g).map(|i| t - i));
        }
        assert_eq!(grid(t, t, A).iter().filter(|&&i| i <= n).count(), 6);
        assert_eq!(grid(t, t, R).iter().filter(|&&i| i <= n).count(), 5);
    }
}

#[test]
fn ordinal_adapter_uses_nine_real_observations() {
    for t in [336, 672] {
        for e in [3 * t / 4, t] {
            for g in [R, M, A] {
                let mut reader = Reads::new(t, e, g);
                for i in 0..=e {
                    if reader.steps.get(reader.count) == Some(&i) {
                        let mut model = [0.; learn::PARAMS];
                        model[0] = i as f64;
                        reader.history.observe(4 + reader.count, &model, true);
                        reader.count += 1;
                    }
                }
                assert_eq!(reader.count, 9);
                assert_eq!(reader.history.checkpoints.len(), 9);
                for (model, i) in reader.history.checkpoints.iter().zip(reader.steps) {
                    assert_eq!(model[0], i as f64);
                }
                let uniform = reader.history.means[0].weights().unwrap();
                assert!(
                    (uniform[0] - reader.steps.iter().sum::<usize>() as f64 / 9.).abs() < 1e-12
                );
            }
        }
    }
}
