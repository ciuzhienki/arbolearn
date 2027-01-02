// The build script appends this code to the previous collector's histogram and trace routines.
mod allocate;
use allocate::{Count, GRID, assign};

struct Settings {
    guards: Vec<u64>,
    quota: Vec<u64>,
    lengths: Vec<usize>,
}

impl Settings {
    fn new(text: &str) -> Self {
        if text == "select" {
            return Self {
                guards: GRID.to_vec(),
                quota: GRID.to_vec(),
                lengths: (0..7).collect(),
            };
        }
        let picks: Vec<u64> = text.split(',').map(|x| x.parse().unwrap()).collect();
        let [quota, rotation, early, fixed, length]: [u64; 5] = picks.try_into().unwrap();
        let mut guards = vec![quota, rotation, early, fixed, 4, 8];
        guards.sort_unstable();
        guards.dedup();
        assert!(guards.iter().all(|v| GRID.contains(v)) && length <= 6);
        Self {
            guards,
            quota: vec![quota],
            lengths: vec![length as usize],
        }
    }
}

struct Case {
    id: u64,
    band: usize,
    law: Law,
    draws: Hist,
    first: [u64; 18],
    next: [u64; 18],
}

impl Case {
    fn new(seed: u64, id: u64, transfer: bool) -> Self {
        let mut random = Rng::new(seed ^ id);
        let u = random.open01();
        let band = if transfer {
            5
        } else {
            2 + (id as usize % 16) / 2
        };
        let level = match band {
            2 => 0.002 + 0.018 * u,
            3 => 0.12 + 0.33 * u,
            4 => 0.02 + 0.10 * u,
            5 if u < 0.018 / 0.118 => 0.002 + (u * 0.118 * 0.018).sqrt(),
            5 => 0.12 - ((1. - u) * 0.118 * 0.10).sqrt(),
            _ => unreachable!(),
        };
        let task = Task::Bridge;
        let law = Law { task, level };
        let mut draws = blank(task);
        let mut calibration = Rng::new(random.next_u64());
        for s in 0..18 {
            for a in 0..3 {
                for _ in 0..8 {
                    add(&mut draws, (s, a, law.sample(s, a, &mut calibration)));
                }
            }
        }
        Self {
            id,
            band,
            law,
            draws,
            first: std::array::from_fn(|_| random.next_u64()),
            next: std::array::from_fn(|_| random.next_u64()),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Clock {
    prepare: Duration,
    schedule: Duration,
    gather: Duration,
    primitive: Duration,
    suffix: Duration,
    evaluate: Duration,
}

struct Round {
    cap: usize,
    hist: [Hist; 4],
    paths: routes::Routes,
    records: Vec<([usize; 17], String)>,
    counts: Count,
}

impl Round {
    fn run(case: &Case, slot: usize, clock: &mut Clock) -> Self {
        let timer = Instant::now();
        let cap = [96, 96, 144, 192][slot];
        let task = Task::Bridge;
        let seeds = if slot == 1 { case.next } else { case.first };
        let mut hist = std::array::from_fn(|_| blank(task));
        let mut records = vec![];
        let mut paths = routes::Routes::default();
        let mode = MODES.iter().find(|x| x.0 == "75").unwrap().1;
        for (state, seed) in seeds.into_iter().enumerate() {
            let log = RefCell::new(Vec::with_capacity(cap));
            let sample = |s, a, rng: &mut Rng| {
                let step = case.law.sample(s, a, rng);
                log.borrow_mut().push((s, a, step));
                step
            };
            let root = Root {
                task,
                state,
                sample: &sample,
                seed,
                cap,
            };
            let row = root.run(mode);
            let mut trace = floor::trace(&root, mode, &row);
            floor::ordered(&mut trace, &row, &log.borrow());
            let ledger = record(task, state, &row, &log.into_inner(), &mut hist, &mut paths);
            records.push((ledger, trace));
        }
        let mut counts = Count::default();
        for row in &hist[0] {
            for &(outcome, n) in &row[3] {
                counts.skills += n as u64;
                counts.falls += u64::from(outcome.fell) * n as u64;
            }
        }
        clock.gather += timer.elapsed();
        Self {
            cap,
            hist,
            paths,
            records,
            counts,
        }
    }

    fn model(&self, earlier: Option<&Self>, suffix: bool) -> Vec<Vec<Counts>> {
        let mut model = merge(Task::Bridge, &self.hist, &[0, 1, 2]);
        if suffix {
            self.paths.share(&mut model);
        }
        if let Some(base) = earlier {
            for layer in &base.hist[..3] {
                for (s, row) in layer.iter().enumerate() {
                    for (a, bins) in row.iter().enumerate() {
                        for &(event, n) in bins {
                            for _ in 0..n {
                                model[s][a].add(event);
                            }
                        }
                    }
                }
            }
            if suffix {
                base.paths.share(&mut model);
            }
        }
        if !suffix {
            for row in &mut model {
                row.truncate(3);
            }
        }
        model
    }

    fn save(
        &self,
        task: &Case,
        earlier: Option<&Self>,
        settings: &Settings,
        clock: &mut Clock,
        out: &mut impl Write,
    ) -> io::Result<()> {
        let total = earlier.map_or(self.counts, |r| r.counts.add(self.counts));
        let gates = settings
            .guards
            .iter()
            .map(|&t| if total.interrupt(t) { '1' } else { '0' })
            .collect::<String>();
        let fee = if earlier.is_some() { 0 } else { 432 };
        writeln!(
            out,
            "case,{},{},{},{},{fee},{gates}",
            task.id, task.band, self.cap, task.law.level
        )?;
        write!(out, "setup")?;
        encode(out, &task.draws)?;
        write!(out, "\ncalls,75")?;
        for (ledger, trace) in &self.records {
            write!(out, ",{}:{trace}", ledger.map(|x| x.to_string()).join(":"))?;
        }
        write!(out, "\nevidence,75")?;
        for layer in &self.hist {
            encode(out, layer)?;
        }
        self.paths.write(out)?;
        writeln!(out)?;
        let setup = merge(Task::Bridge, std::slice::from_ref(&task.draws), &[0]);
        let start = Instant::now();
        let [_, primitive] = pooled(&setup, &self.model(earlier, false));
        clock.primitive += start.elapsed();
        let start = Instant::now();
        let [_, suffix] = pooled(&setup, &self.model(earlier, true));
        clock.suffix += start.elapsed();
        let mut emit = |label: &str, policy: &[usize]| -> io::Result<()> {
            let timer = Instant::now();
            let scores = score::evaluate(&task.law, policy);
            clock.evaluate += timer.elapsed();
            let text: String = policy
                .iter()
                .map(|&a| char::from_digit(a as u32, 10).unwrap())
                .collect();
            write!(out, "policy,{label},{text}")?;
            for x in scores {
                write!(out, ",{x:.12}")?;
            }
            writeln!(out)
        };
        let change = |table: &[usize], before, after, limit| {
            table
                .iter()
                .enumerate()
                .map(|(s, &a)| {
                    if a == before && 18 - s > limit {
                        after
                    } else {
                        a
                    }
                })
                .collect::<Vec<_>>()
        };
        emit("Primitive", &primitive)?;
        emit("Force", &change(&primitive, 1, 3, 0))?;
        emit("Suffix", &suffix)?;
        emit("Interrupt", &change(&suffix, 3, 1, 0))?;
        if self.cap == 144 {
            for &i in &settings.lengths {
                emit(&format!("L{i}"), &change(&suffix, 3, 1, 3 * i))?;
            }
        }
        Ok(())
    }
}

fn pool(
    seed: u64,
    id: u64,
    shift: bool,
    settings: &Settings,
    out: &mut impl Write,
    clocks: &mut [Clock; 4],
) -> io::Result<()> {
    let timer = Instant::now();
    let mut ids: [u64; 6] = std::array::from_fn(|j| 16 * id + j as u64);
    ids.sort_by_key(|i| Rng::new(seed ^ (i + 8)).next_u64());
    let cases = ids.map(|i| Case::new(seed, i, shift));
    clocks[0].prepare += timer.elapsed();
    let first = cases.each_ref().map(|x| Round::run(x, 0, &mut clocks[0]));
    let timer = Instant::now();
    let observed = first.each_ref().map(|x| x.counts);
    let choices = settings
        .quota
        .iter()
        .map(|&t| assign(t, &observed))
        .collect::<Vec<_>>();
    clocks[0].schedule += timer.elapsed();
    write!(out, "pool,{id}")?;
    for x in observed {
        write!(out, ",{}:{}", x.falls, x.skills)?;
    }
    writeln!(out)?;
    for (t, [quota, stop, rotate, matched]) in settings.quota.iter().zip(choices) {
        writeln!(out, "plan,{t},{quota},{stop},{rotate},{matched}")?;
    }
    for (task, prefix) in cases.iter().zip(&first) {
        prefix.save(task, None, settings, &mut clocks[0], out)?;
        for (slot, clock) in clocks.iter_mut().enumerate().skip(1) {
            let row = Round::run(task, slot, clock);
            row.save(task, (slot == 1).then_some(prefix), settings, clock, out)?;
        }
    }
    Ok(())
}

fn main() -> io::Result<ExitCode> {
    let args: Vec<u64> = env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let [seed, regular, transfer]: [u64; 3] = args
        .try_into()
        .expect("supply seed, main count, and transfer count");
    assert!(regular > 0 && regular + transfer <= 10000);
    let settings = Settings::new(
        &env::var("BRIDGE_GRID").expect("require a selection phase or locked choices"),
    );
    if settings.quota.len() > 1 {
        assert!(transfer == 0 && regular <= 384);
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for (group, start, count) in [("main", 0, regular), ("transfer", regular, transfer)] {
        if count == 0 {
            continue;
        }
        let mut clocks = [Clock::default(); 4];
        for i in start..start + count {
            pool(
                seed,
                i,
                group == "transfer",
                &settings,
                &mut out,
                &mut clocks,
            )?;
        }
        for (slot, c) in clocks.into_iter().enumerate() {
            let totals = [
                c.prepare,
                c.schedule,
                c.gather,
                c.primitive,
                c.suffix,
                c.evaluate,
            ];
            eprintln!(
                "{group}\t{slot}\t{}",
                totals.map(|v| v.as_nanos().to_string()).join("\t")
            );
        }
    }
    out.flush()?;
    Ok(ExitCode::SUCCESS)
}
