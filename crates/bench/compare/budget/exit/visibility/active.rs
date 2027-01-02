//! Compare paired estimators on the same sampled transitions. See docs/performance/budget/verification/active.md.

use super::*;
use arbolearn::rng::Rng;

#[cfg(test)]
#[path = "active/tests.rs"]
mod tests;

const N: usize = 128;
const ARMS: [&str; 9] = [
    "raw",
    "clock",
    "model",
    "active",
    "independent",
    "fullclock",
    "full",
    "raw256",
    "fullclock256",
];

#[derive(Clone, Copy)]
struct Noise {
    seed: u64,
    pay: f64,
}

impl Noise {
    fn draw(stream: &mut Rng) -> Self {
        Self {
            seed: stream.next_u64(),
            pay: stream.open01(),
        }
    }
}

struct Observation {
    next: Option<usize>,
    reward: f64,
}

fn observe(
    model: &Mdp,
    state: usize,
    action: usize,
    shock: Noise,
    payments: bool,
) -> Result<Observation> {
    let step = model.sample(state, action, &mut Rng::new(shock.seed))?;
    let reward = if payments {
        f64::from(shock.pay < step.reward)
    } else {
        step.reward
    };
    let next = if step.end.done() {
        None
    } else {
        assert_eq!(step.discount, 1.);
        Some(step.observation.state)
    };
    Ok(Observation { next, reward })
}

struct Comparison<'a> {
    policies: [&'a Policy; 2],
    model: &'a Mdp,
    critic: &'a [f64],
    payments: bool,
}

// Only the callback has access to the true simulator.
type Sampler<'a> = dyn Fn(usize, usize, Noise) -> Result<Observation> + 'a;

#[derive(Default)]
struct Ledger {
    hits: usize,
    prefix: usize,
    suffix: usize,
    model: usize,
    slots: usize,
    all_rows: usize,
    all_slots: usize,
}

impl Comparison<'_> {
    fn reference(&self, s: usize, a: usize, shock: Noise, gamma: f64) -> Result<f64> {
        let model = observe(self.model, s, a, shock, self.payments)?;
        let u = match model.next {
            Some(t) => *self.critic.get(t).ok_or("missing reference value")?,
            None => 0.,
        };
        Ok(model.reward + gamma * u - self.model.action_value(s, a, gamma, self.critic)?)
    }

    fn episode(
        &self,
        sample: &Sampler<'_>,
        stream: &mut Rng,
        ledger: &mut Ledger,
        measure: bool,
    ) -> Result<[f64; 7]> {
        let mut total = [0.; 7];
        let mut states = [Some(self.model.start()); 2];
        let mut shared = true;
        let mut tokens = 0;
        for t in 0..STEPS {
            let choice = |s: Option<usize>, policy: &Policy| {
                s.map(|s| incumbent(policy, s).map(|a| (s, a))).transpose()
            };
            let choices = [
                choice(states[0], self.policies[0])?,
                choice(states[1], self.policies[1])?,
            ];
            let live = choices.iter().flatten().count();
            if live == 0 {
                break;
            }
            let distinct = choices[0] != choices[1];
            if shared && distinct {
                ledger.hits += 1;
                shared = false;
            }
            // Decide before the draw. Charge one sample and one full expectation per live side.
            let funded = measure && distinct && tokens >= 2 * live;
            if funded {
                tokens -= 2 * live;
                ledger.model += 2 * live;
            }
            let shock = Noise::draw(stream);
            let independent = Noise::draw(stream);
            let keep = stream.open01() < GAMMA;
            let gamma = if t + 1 == STEPS { 0. } else { GAMMA };
            if shared {
                let (s, a) = choices[0].ok_or("empty common prefix")?;
                states = [sample(s, a, shock)?.next; 2];
                tokens += 1;
                ledger.prefix += 1;
            } else {
                ledger.suffix += live;
                let (mut raw, mut clock, mut centered, mut decoupled) = (0., 0., 0., 0.);
                for ((state, side), sign) in states.iter_mut().zip(choices).zip([-1., 1.]) {
                    let Some((s, a)) = side else { continue };
                    let real = sample(s, a, shock)?;
                    *state = real.next;
                    raw += sign * real.reward;
                    if let Some(next) = real.next
                        && gamma > 0.
                    {
                        clock += sign
                            * (gamma - f64::from(keep))
                            * self.critic.get(next).ok_or("missing critic")?;
                    }
                    if measure && distinct {
                        let width = row(self.model, s, a)?.len();
                        ledger.all_rows += 2;
                        ledger.all_slots += 2 * width;
                        centered += sign * self.reference(s, a, shock, gamma)?;
                        if funded {
                            ledger.slots += 2 * width;
                            decoupled += sign * self.reference(s, a, independent, gamma)?;
                        }
                    }
                }
                let paid = |x| if funded { x } else { 0. };
                let increments = [
                    raw,
                    raw + paid(clock),
                    raw - paid(centered),
                    raw + paid(clock - centered),
                    raw + paid(clock - decoupled),
                    raw + clock,
                    raw + clock - centered,
                ];
                for (x, y) in total.iter_mut().zip(increments) {
                    *x += y;
                }
            }
            if !keep {
                break;
            }
        }
        Ok(total)
    }

    fn estimate(&self, seed: u64, sample: &Sampler<'_>) -> Result<([f64; 9], Ledger, usize)> {
        let mut ledger = Ledger::default();
        let mut extra = Ledger::default();
        let mut sums = [0.; 9];
        if self.policies[0] != self.policies[1] {
            let mut stream = Rng::new(seed);
            for i in 0..2 * N {
                let basic = i < N;
                let log = if basic { &mut ledger } else { &mut extra };
                let y = self.episode(sample, &mut stream.fork(), log, basic)?;
                if basic {
                    for (total, v) in sums.iter_mut().zip(y) {
                        *total += v / N as f64;
                    }
                }
                sums[7] += y[0] / (2 * N) as f64;
                sums[8] += y[5] / (2 * N) as f64;
            }
        }
        assert!(sums.iter().all(|x| x.is_finite()));
        assert!(ledger.model <= ledger.prefix && ledger.model <= ledger.all_rows);
        let real256 = ledger.prefix + ledger.suffix + extra.prefix + extra.suffix;
        Ok((sums, ledger, real256))
    }
}

fn stream(task: Task, seed: u64, offset: u64) -> u64 {
    let id: u64 = match task {
        Task::Lake => 1,
        Task::Cliff => 2,
        Task::Contracts => 3,
    };
    (1_u64 << 63) | (offset << 58) | (id << 54) | seed
}

// Offline support check. Inspect every reachable positive-mass edge, including rare outcomes absent from the validation sample.
fn support(world: &Mdp, policy: &Policy) -> Result<(f64, f64, bool)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack = vec![world.start()];
    let (mut low, mut high, mut terminal) = (f64::INFINITY, f64::NEG_INFINITY, false);
    while let Some(s) = stack.pop() {
        if !seen.insert(s) {
            continue;
        }
        let Some(a) = *policy.get(s).ok_or("missing policy")? else {
            terminal = true;
            continue;
        };
        for edge in row(world, s, a)? {
            low = low.min(edge.reward);
            high = high.max(edge.reward);
            stack.push(edge.next);
        }
    }
    Ok((low, high, terminal))
}

fn record(panel: u64, task: Task, seed: u64, trial: &Replay, pair: &str) -> Result<()> {
    let x = trial.initial();
    let (y, offset, prepare, draws) = match pair {
        "sm" => (&trial.more, 1, trial.more_rows.iter().sum::<usize>(), 0),
        "sc" => (
            &trial.fresh,
            2,
            trial.frozen.roots + trial.assembly + trial.fresh_rows.iter().sum::<usize>(),
            trial.draws,
        ),
        _ => return Err("unknown comparison".into()),
    };
    let env = trial.world();
    let payments = task == Task::Contracts;
    let (model, critic) = trial.reference();
    let prepared = Comparison {
        policies: [x, y],
        model,
        critic,
        payments,
    };
    let sample = |s, a, z| observe(env, s, a, z, payments);
    let (scores, work, real256) = prepared.estimate(stream(task, seed, offset), &sample)?;
    let chosen = scores
        .iter()
        .map(|&v| if v > 0. { '1' } else { '0' })
        .collect::<String>();
    let left = score(env, x)?;
    let right = score(env, y)?;
    let common = trial.common_rows() + trial.frozen.roots;
    let mut line = format!(
        "{panel},{task:?},{seed},{pair},{},{},{left},{right},{common},{prepare},{draws},{},{},{},{},{},{},{},{real256},{chosen}",
        moves(x)?,
        moves(y)?,
        work.hits,
        work.prefix,
        work.suffix,
        work.model,
        work.slots,
        work.all_rows,
        work.all_slots
    );
    for v in scores {
        write!(line, ",{v}")?;
    }
    for p in [x, y] {
        let (low, high, terminal) = support(env, p)?;
        write!(line, ",{low},{high},{terminal}")?;
    }
    println!("{line}");
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(
        "panel,task,seed,pair,left,right,s_j,t_j,common,prepare,draws,hits,prefix,suffix,model_rows,slots,all_rows,all_slots,real256,chosen,{},s_min,s_max,s_end,t_min,t_max,t_end",
        ARMS.join(",")
    );
    panels(9040, |panel, task, seed, trust| {
        let data = replay::decide(task, seed, trust)?.finish()?;
        record(panel, task, seed, &data, "sm")?;
        record(panel, task, seed, &data, "sc")
    })
}
