//! Extend a deployed two-offer search without repeating the root or its paid visits.
mod schedule;

use arbolearn::{
    model::{self, Evaluator, ModelSearch, Prediction, Transition},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use schedule::{Distribution, Evidence, Plan, Rule, SCALE};
use std::{
    cmp::Reverse,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FULL: u128 = 10_000_u128.pow(8);
const LIMIT: u128 = FULL / 100 * 95;
const LEVELS: [usize; 2] = [4, 16];

include!(env!("INCREMENT_HELPERS"));

#[derive(Clone)]
struct Observations {
    seed: u64,
    n: u8,
    a: [u16; 32],
    b: [u16; 32],
    paid: [u16; 32],
}

fn draw(rng: &mut Rng) -> Observations {
    let n = if rng.next_u64() & 1 == 0 { 2 } else { 8 };
    let rates: [f64; 32] = std::array::from_fn(|_| rng.open01());
    let mut trials = Rng::new(rng.next_u64());
    let mut bits = |size| {
        rates.map(|p| (0..size).fold(0u16, |v, j| v | (u16::from(trials.open01() < p) << j)))
    };
    Observations {
        seed: rng.next_u64(),
        n,
        a: bits(n),
        b: bits(n),
        paid: bits(16),
    }
}

struct Forecast {
    n: u8,
    count: [u8; 32],
}

fn fit(x: &Observations) -> Forecast {
    Forecast {
        n: 2 * x.n,
        count: std::array::from_fn(|i| (x.a[i].count_ones() + x.b[i].count_ones()) as u8),
    }
}

struct Search<'a> {
    model: Measured<&'a Contract<'a>>,
    value: f64,
    order: Vec<(usize, f32)>,
    seed: u64,
    hits: [u8; 10],
    visits: u64,
}

impl<'a> Search<'a> {
    fn start(contract: &'a Contract<'a>, seed: u64) -> Result<Self> {
        let mut model = Measured::new(contract);
        let obs = Discrete::new(0, (0..32).collect::<Vec<_>>());
        let mut roots = Vec::new();
        model.initial(&[&obs], &mut roots);
        let Prediction::Decision {
            handle: 0,
            player: 0,
            value,
            actions,
            priors,
        } = roots.pop().ok_or("missing prediction")?
        else {
            return Err("invalid prediction".into());
        };
        let mut order = actions.into_iter().zip(priors).collect::<Vec<_>>();
        let k = &contract.forecast.count;
        order.sort_unstable_by_key(|&(a, _)| (Reverse(k[a]), a));
        let tied = order.iter().take_while(|x| k[x.0] == k[order[0].0]).count();
        let slot = Rng::new(seed).index(tied).ok_or("empty tie")?;
        order[..=slot].rotate_right(1);
        let mut state = Self {
            model,
            value,
            order,
            seed,
            hits: [0; 10],
            visits: 0,
        };
        state.next()?;
        Ok(state)
    }

    fn next(&mut self) -> Result<()> {
        let offset = self.visits as usize / 2;
        let pair = &self.order[offset..offset + 2];
        let root = Prediction::Decision {
            handle: 0,
            player: 0,
            value: self.value,
            actions: pair.iter().map(|e| e.0).collect(),
            priors: pair.iter().map(|e| e.1).collect(),
        };
        let config = Config {
            seed: self.seed,
            interior: Interior::Puct {
                c: 0.4,
                fpu: 0.2,
                loss: None,
            },
            ..Config::default()
        };
        let mut tree = ModelSearch::new(&root, config)?;
        tree.begin(Spec {
            noise: Noise::Zero,
            root: RootPolicy::Halving { candidates: 2 },
            ..Spec::halving(4)
        })?;
        model::single(&mut tree, &mut self.model, 1, || false)?;
        let result = tree.outcome();
        let f = self.model.inner.forecast;
        for (j, &(i, _)) in pair.iter().enumerate() {
            let edge = result
                .root_node()
                .edges()
                .find(|e| e.action == i)
                .ok_or("missing offer")?;
            let q = 9. * f64::from(f.count[i]) / f64::from(f.n);
            let h = (edge.value().ok_or("missing value")? - 0.95 * q) * 320. / 9.;
            if edge.visits != 2
                || !(0.0..=16.0).contains(&h.round())
                || (h - h.round()).abs() > 1e-7
            {
                return Err("invalid payment evidence".into());
            }
            self.hits[offset + j] = h.round() as u8;
        }
        self.visits += result.visits().1;
        let calls = self.model.counts();
        if self.visits != 2 * (offset + 2) as u64
            || calls.initial_rows != 1
            || calls.initial_batches != 1
            || calls.recurrent_rows != self.visits as usize
            || calls.recurrent_batches != calls.recurrent_rows
        {
            return Err("incorrect model work".into());
        }
        Ok(())
    }

    fn k(&self, j: usize) -> u8 {
        self.model.inner.forecast.count[self.order[j].0]
    }

    fn total(&self, j: usize) -> u8 {
        self.k(j) + self.hits[j]
    }

    fn evidence(&self, played: usize) -> Evidence {
        let n = usize::from(self.model.inner.forecast.n);
        Evidence {
            n,
            level: usize::from(n == 16),
            chosen: self.total(played),
            best: self.total(0).max(self.total(1)),
            next: std::array::from_fn(|j| self.k(j + 2)),
        }
    }
}

struct Picks {
    mask: u8,
    proposed: [usize; 8],
    chosen: [usize; 8],
}

fn protect(states: &[Search<'_>], current: &[usize; 8], start: usize, risks: &[Table]) -> Picks {
    let mut positive = 0;
    let mut proposed = *current;
    let items: [Offer; 8] = std::array::from_fn(|i| {
        let x = &states[i];
        let t = x.total(current[i]);
        let mut best = if start == 1 {
            t
        } else {
            x.total(0).max(x.total(1))
        };
        for j in start..x.visits as usize / 2 {
            let s = x.total(j);
            if s > best {
                best = s;
                proposed[i] = j;
            }
        }
        if proposed[i] == current[i] {
            return Offer { gain: 0, risk: 0 };
        }
        positive |= 1 << i;
        let n = x.model.inner.forecast.n;
        Offer {
            gain: i32::from(best - t) * (SCALE / (i32::from(n) + 18)),
            risk: risks[usize::from(n == 16)][usize::from(t)][usize::from(best)],
        }
    });
    let mask = optimize(&items, positive);
    let chosen = std::array::from_fn(|i| {
        if mask >> i & 1 != 0 {
            proposed[i]
        } else {
            current[i]
        }
    });
    Picks {
        mask,
        proposed,
        chosen,
    }
}

struct Cell {
    actions: [usize; 5],
    counts: [usize; 3],
    hits: [u8; 10],
}

struct Record {
    times: [u128; 8],
    masks: [u8; 2],
    plan: Plan,
    cells: [Cell; 8],
}

fn decide(
    inputs: &[Observations; 8],
    rule: Rule,
    budget: usize,
    risks: &[Table],
    cdf: &[Distribution],
) -> Result<Record> {
    let begin = Instant::now();
    let forecasts = inputs.each_ref().map(fit);
    let contracts: [Contract<'_>; 8] = std::array::from_fn(|i| Contract {
        forecast: &forecasts[i],
        paid: &inputs[i].paid,
    });
    let fitted = Instant::now();
    let mut states = contracts
        .iter()
        .zip(inputs)
        .map(|(c, x)| Search::start(c, x.seed))
        .collect::<Result<Vec<_>>>()?;
    let paid = Instant::now();
    let base = protect(&states, &[0; 8], 1, risks);
    let initial = Instant::now();
    let (plan, extra, placed, extended, settled) = if rule == Rule::Keep {
        let unchanged = Picks {
            mask: 0,
            proposed: base.chosen,
            chosen: base.chosen,
        };
        (Plan::default(), unchanged, initial, initial, initial)
    } else {
        let plan = if let Rule::Fixed(pairs) = rule {
            Plan {
                pairs,
                ..Plan::default()
            }
        } else {
            let visible = std::array::from_fn(|i| states[i].evidence(base.chosen[i]));
            schedule::assign(rule, budget, &visible, risks, cdf)
        };
        let placed = Instant::now();
        for (state, count) in states.iter_mut().zip(plan.pairs) {
            for _ in 0..count {
                state.next()?;
            }
        }
        let searched = Instant::now();
        let extra = protect(&states, &base.chosen, 2, risks);
        (plan, extra, placed, searched, Instant::now())
    };
    let cells = std::array::from_fn(|i| {
        let x = &states[i];
        let counts = x.model.counts();
        Cell {
            actions: [
                0,
                base.proposed[i],
                base.chosen[i],
                extra.proposed[i],
                extra.chosen[i],
            ]
            .map(|slot| x.order[slot].0),
            counts: [
                x.visits as usize,
                counts.initial_rows,
                counts.recurrent_rows,
            ],
            hits: x.hits,
        }
    });
    drop(states);
    let end = Instant::now();
    let times = [
        end - begin,
        fitted - begin,
        paid - fitted,
        initial - paid,
        placed - initial,
        extended - placed,
        settled - extended,
        end - settled,
    ]
    .map(|span| span.as_nanos());
    Ok(Record {
        times,
        masks: [base.mask, extra.mask],
        plan,
        cells,
    })
}

fn collect(out: &mut impl Write, line: &str, risks: &[Table], cdf: &[Distribution]) -> Result<()> {
    let mut job = line.split('\t');
    let i = job.next().ok_or("index")?.parse::<usize>()?;
    let seed = job.next().ok_or("seed")?.parse::<u64>()?;
    let mut rng = Rng::new(seed);
    let start = Instant::now();
    let inputs = std::array::from_fn(|_| draw(&mut rng));
    let draw_ns = start.elapsed().as_nanos();
    let mut decisions = Vec::new();
    for token in job {
        let mut parts = token.split(':');
        let budget = parts.next().ok_or("budget")?.parse()?;
        let name = parts.next().ok_or("method")?;
        let plan = parts.next().ok_or("plan")?;
        if parts.next().is_some() {
            return Err("invalid task".into());
        }
        let rule = Rule::parse(name, plan, budget)?;
        decisions.push((token, decide(&inputs, rule, budget, risks, cdf)?));
    }
    writeln!(out, "P\t{i}\t{seed}\t{draw_ns}")?;
    for x in &inputs {
        write!(out, "R\t{}\t{}\t", x.n, x.seed)?;
        for j in 0..32 {
            write!(out, "{:04x}{:04x}{:04x}", x.a[j], x.b[j], x.paid[j])?;
        }
        writeln!(out)?;
    }
    for (tag, d) in decisions {
        write!(out, "D\t{tag}\t{}\t{}", d.masks[0], d.masks[1])?;
        for v in d.times {
            write!(out, "\t{v}")?;
        }
        for (i, c) in d.cells.iter().enumerate() {
            write!(out, "\t{}", d.plan.pairs[i])?;
            for v in d.plan.priority[i] {
                write!(out, ",{v}")?;
            }
            for v in c.actions.into_iter().chain(c.counts) {
                write!(out, ",{v}")?;
            }
            for h in &c.hits[..c.counts[0] / 2] {
                write!(out, ",{h}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut input = io::stdin().lock().lines();
    let panel = input.next().ok_or("no panel")??;
    let mut out = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let risks = LEVELS.map(|n| table(n + 16));
    let built = Instant::now();
    let cdf = if panel.starts_with("blind-") {
        LEVELS.into_iter().map(schedule::predictive).collect()
    } else {
        vec![]
    };
    let stop = Instant::now();
    let extra_ns = if cdf.is_empty() {
        0
    } else {
        (stop - built).as_nanos()
    };
    write!(
        out,
        "T\t{panel}\t{}\t{extra_ns}",
        (built - start).as_nanos()
    )?;
    for v in risks.iter().flatten().flatten() {
        write!(out, "\t{v}")?;
    }
    writeln!(out)?;
    for line in input {
        collect(&mut out, &line?, &risks, &cdf)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_and_stop_reuse_the_paid_prefix() -> Result<()> {
        let risks = LEVELS.map(|n| table(n + 16));
        let cdf = LEVELS.map(schedule::predictive);
        let mut rng = Rng::new(311);
        let mut inputs = std::array::from_fn(|_| draw(&mut rng));
        for x in &mut inputs {
            x.paid.fill(u16::MAX);
        }
        let plan = [1; 8];
        let keep = decide(&inputs, Rule::Keep, 32, &risks, &[])?;
        for (full, stop) in [
            (Rule::Gain, Rule::Stop),
            (Rule::Fixed(plan), Rule::FixedStop(plan)),
        ] {
            let a = decide(&inputs, full, 32, &risks, &cdf)?;
            let b = decide(&inputs, stop, 32, &risks, &cdf)?;
            assert_eq!(a.masks, b.masks);
            assert_eq!(b.plan.pairs, [0; 8]);
            for i in 0..8 {
                assert_eq!(keep.cells[i].counts, [4, 1, 4]);
                assert_eq!(a.cells[i].counts, [8, 1, 8]);
                assert_eq!(b.cells[i].counts, [4, 1, 4]);
                assert_eq!(a.cells[i].actions, b.cells[i].actions);
                assert_eq!(b.cells[i].actions, keep.cells[i].actions);
                assert_eq!(a.cells[i].hits[..4], [16; 4]);
            }
        }
        Ok(())
    }

    #[test]
    fn scheduling_cannot_observe_later_payments() -> Result<()> {
        let risks = LEVELS.map(|n| table(n + 16));
        let cdf = LEVELS.map(schedule::predictive);
        let mut rng = Rng::new(317);
        let mut inputs = std::array::from_fn(|_| draw(&mut rng));
        let original = inputs.clone();
        for x in &mut inputs {
            let f = fit(x);
            let model = Contract {
                forecast: &f,
                paid: &x.paid,
            };
            let state = Search::start(&model, x.seed)?;
            let first = state.order[0].0;
            let second = state.order[1].0;
            drop(state);
            for (j, value) in x.paid.iter_mut().enumerate() {
                if j != first && j != second {
                    *value = !*value;
                }
            }
        }
        for rule in [
            Rule::Room,
            Rule::Gain,
            Rule::Stop,
            Rule::FixedStop([1; 8]),
            Rule::Count([1; 8]),
        ] {
            for budget in [16, 32] {
                let rule = match rule {
                    Rule::FixedStop(_) if budget == 16 => Rule::FixedStop([1, 1, 1, 1, 0, 0, 0, 0]),
                    Rule::Count(_) if budget == 16 => Rule::Count([1, 1, 1, 1, 0, 0, 0, 0]),
                    other => other,
                };
                let first = decide(&original, rule, budget, &risks, &cdf)?;
                let second = decide(&inputs, rule, budget, &risks, &cdf)?;
                assert_eq!(first.plan, second.plan);
                assert_eq!(first.masks[0], second.masks[0]);
                for (a, b) in first.cells.iter().zip(&second.cells) {
                    assert_eq!(a.actions[..3], b.actions[..3]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn one_admissible_proposal_may_block_another() {
        let items: [Offer; 8] = std::array::from_fn(|_| Offer { gain: 3, risk: 300 });
        assert_eq!(optimize(&items, 2), 2);
        assert_eq!(optimize(&items, 3), 1);
    }
}
