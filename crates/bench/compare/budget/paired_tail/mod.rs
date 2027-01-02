//! Stop a fixed paired comparison using deterministic discounted tail bounds.

use super::{
    CAP, FiniteModel, Frozen, GAMMA, Mdp, Measured, Result, SMALL, STEPS, Task, calibrated_priors,
    moves, panels, sample, search, tasks,
};
use arbolearn::{rng::Rng, root::BranchSamples, utility::Backup};

const PAIRS: usize = 16;
const LIMIT: usize = 2560;
type Interval = (f64, f64);
type Policy<'a> = &'a [Option<usize>];

struct Bounds {
    step: Interval,
    tails: Vec<Interval>,
}

impl Bounds {
    fn new((lo, hi): Interval, horizon: usize) -> Self {
        assert!(lo.is_finite() && hi.is_finite() && lo <= 0. && hi >= 0. && horizon > 0);
        let mut tails = vec![(0., 0.)];
        let mut child = (0., 0.);
        for _ in 0..horizon {
            let update = |reward| {
                Backup {
                    reward,
                    discount: GAMMA,
                }
                .enclose(child)
            };
            child = (update(lo).0, update(hi).1);
            tails.push(child);
        }
        Self {
            step: (lo, hi),
            tails,
        }
    }

    fn horizon(&self) -> usize {
        self.tails.len() - 1
    }
}

#[derive(Clone, Copy)]
struct Draw {
    dynamics: u64,
    payment: f64,
}

#[derive(Clone, Copy)]
struct Transition {
    edge: Backup<f64>,
    next: Option<usize>,
}

// The verifier only sees this simulator interface and the public reward range.
type Simulator<'a> = dyn Fn(usize, usize, Draw) -> Result<Transition> + 'a;

#[derive(Default, Clone, Copy)]
struct Work {
    calls: usize,
    shared: usize,
    checks: usize,
    enclosed: usize,
    backed: usize,
}

struct Side {
    state: Option<usize>,
    edges: Vec<Backup<f64>>,
}

impl Side {
    fn push(&mut self, step: Transition, bounds: &Bounds) -> Result<()> {
        let Backup { reward, discount } = step.edge;
        if !(bounds.step.0..=bounds.step.1).contains(&reward)
            || !(0.0..=GAMMA).contains(&discount)
            || self.state.is_none()
            || self.edges.len() == bounds.horizon()
            || (discount > 0. && step.next.is_none() && self.edges.len() + 1 < bounds.horizon())
        {
            return Err("invalid transition or reward range".into());
        }
        self.edges.push(step.edge);
        self.state = if discount == 0. || self.edges.len() == bounds.horizon() {
            None
        } else {
            step.next
        };
        Ok(())
    }

    fn score(&self) -> f64 {
        self.edges.iter().rev().fold(0., |v, e| e.apply(v))
    }

    fn read(&self, bounds: &Bounds, work: &mut Work) -> Result<[f64; 3]> {
        let point = self.score();
        work.backed += self.edges.len();
        if self.state.is_none() {
            return Ok([point; 3]);
        }
        let n = bounds.horizon() - self.edges.len();
        let tail = *bounds.tails.get(n).ok_or("invalid horizon")?;
        work.enclosed += self.edges.len();
        let (lo, hi) = self.edges.iter().rev().fold(tail, |b, e| e.enclose(b));
        assert!(lo <= point && point <= hi);
        Ok([lo, point, hi])
    }
}

struct Pair {
    sides: [Side; 2],
    rng: Rng,
    forked: bool,
    calls: usize,
    shared: usize,
}

impl Pair {
    fn new(start: usize, seed: u64) -> Self {
        Self {
            sides: std::array::from_fn(|_| Side {
                state: Some(start),
                edges: Vec::new(),
            }),
            rng: Rng::new(seed),
            forked: false,
            calls: 0,
            shared: 0,
        }
    }

    fn done(&self) -> bool {
        self.sides.iter().all(|s| s.state.is_none())
    }

    // No next shock is requested if the whole paired step cannot be paid.
    fn step(&mut self, trial: &Trial<'_>, available: usize) -> Result<bool> {
        let choice = |s: &Side, policy: Policy<'_>| {
            s.state
                .map(|state| {
                    policy
                        .get(state)
                        .copied()
                        .flatten()
                        .map(|a| (state, a))
                        .ok_or("missing action")
                })
                .transpose()
        };
        let [left, right] = &mut self.sides;
        let [short, long] = trial.policies;
        let a = choice(left, short)?;
        let b = choice(right, long)?;
        if a.is_none() && b.is_none() {
            return Ok(true);
        }
        let same = !self.forked && a == b;
        let cost = if same {
            1
        } else {
            usize::from(a.is_some()) + usize::from(b.is_some())
        };
        if cost > available {
            return Ok(false);
        }
        self.calls += cost;
        let draw = Draw {
            dynamics: self.rng.next_u64(),
            payment: self.rng.open01(),
        };
        if same {
            let (s, action) = a.ok_or("empty prefix")?;
            let sample = (trial.simulate)(s, action, draw)?;
            self.shared += 1;
            left.push(sample, trial.bounds)?;
            right.push(sample, trial.bounds)?;
        } else {
            self.forked = true;
            for (side, request) in [(left, a), (right, b)] {
                if let Some((s, action)) = request {
                    side.push((trial.simulate)(s, action, draw)?, trial.bounds)?;
                }
            }
        }
        Ok(true)
    }

    fn score(&self) -> f64 {
        let [a, b] = &self.sides;
        b.score() - a.score()
    }
}

struct Trial<'a> {
    policies: [Policy<'a>; 2],
    bounds: &'a Bounds,
    simulate: &'a Simulator<'a>,
}

#[derive(Default, Clone, Copy)]
struct Stop {
    work: Work,
    low: f64,
    point: f64,
    high: f64,
}

fn inspect(pairs: &[Pair], bounds: &Bounds, work: &mut Work) -> Result<Stop> {
    work.checks += 1;
    let mut samples = [
        BranchSamples::new(),
        BranchSamples::new(),
        BranchSamples::new(),
    ];
    for pair in pairs {
        let [a, b] = &pair.sides;
        let [al, ap, ah] = a.read(bounds, work)?;
        let [bl, bp, bh] = b.read(bounds, work)?;
        for (values, diff) in samples.iter_mut().zip([bl - ah, bp - ap, bh - al]) {
            values.observe(diff)?;
        }
    }
    let [lo, point, hi] = samples;
    let stop = Stop {
        work: *work,
        low: lo.branch(())?.value,
        point: point.branch(())?.value,
        high: hi.branch(())?.value,
    };
    assert!(stop.low <= stop.point && stop.point <= stop.high);
    Ok(stop)
}

fn funded(trial: &Trial<'_>, pairs: &mut [Pair], limit: usize) -> Result<Stop> {
    let mut work = Work::default();
    for round in 1..=trial.bounds.horizon() {
        for pair in &mut *pairs {
            let before = pair.calls;
            let shared = pair.shared;
            if !pair.step(trial, limit - work.calls)? {
                return inspect(pairs, trial.bounds, &mut work);
            }
            work.calls += pair.calls - before;
            work.shared += pair.shared - shared;
        }
        let last = work.calls == limit || pairs.iter().all(Pair::done);
        if last || round.is_power_of_two() {
            let stop = inspect(pairs, trial.bounds, &mut work)?;
            if last || stop.low > 0. || stop.high <= 0. {
                return Ok(stop);
            }
        }
    }
    Err("incomplete final round".into())
}

fn complete(pairs: &[Pair]) -> Result<(f64, usize, usize)> {
    let mut total = BranchSamples::new();
    for p in pairs {
        assert!(p.done());
        total.observe(p.score())?;
    }
    Ok((
        total.branch(())?.value,
        pairs.iter().map(|p| p.calls).sum(),
        pairs.iter().map(|p| p.shared).sum(),
    ))
}

fn simulator(
    world: &Mdp,
    payments: bool,
    s: usize,
    action: usize,
    draw: Draw,
) -> Result<Transition> {
    let step = world.sample(s, action, &mut Rng::new(draw.dynamics))?;
    if step.end == arbolearn::rl::End::Truncated {
        return Err("external truncation before the validation horizon".into());
    }
    let reward = if payments {
        f64::from(draw.payment < step.reward)
    } else {
        step.reward
    };
    let next = (!step.end.done()).then_some(step.observation.state);
    Ok(Transition {
        edge: Backup {
            reward,
            discount: if next.is_none() {
                0.
            } else {
                GAMMA * step.discount
            },
        },
        next,
    })
}

fn record(panel: u64, task: Task, seed: u64, trust: f64, bounds: &Bounds) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let dynamics = scenario.model(&a)?;
    let critic = tasks::solve(&scenario.model(&b)?)?;
    let pool = scenario.model(&a.pooled(&b))?;
    let priors = calibrated_priors(&pool, &tasks::solve(&pool)?, trust)?;
    let centered = FiniteModel::with_policy(&dynamics, GAMMA, &critic, &priors)?.center_chance()?;
    let slots: usize = centered
        .nodes()
        .iter()
        .filter(|n| n.chance)
        .map(|n| n.edges.len())
        .sum();
    let mut model = Measured::new(centered);
    let mut freeze = |budget| search(&dynamics, &mut model, budget, |_, _, _| Ok(()));
    let short: Frozen = freeze(SMALL)?;
    let long: Frozen = freeze(CAP)?;
    assert_eq!(short.work.initial_rows, long.work.initial_rows);
    let task_id = match task {
        Task::Lake => 1u64,
        Task::Cliff => 2,
        Task::Contracts => 3,
    };
    let key = 0xf171_0000_0000_0000 | (task_id << 40) | (seed << 8);
    let changed = short.changes(&long);
    let (choice, two, full) = if changed == 0 {
        (Stop::default(), (0., 0, 0), (0., 0, 0))
    } else {
        let run = |s, a, shock| simulator(&scenario.task, task == Task::Contracts, s, a, shock);
        let trial = Trial {
            policies: [&short.policy, &long.policy],
            bounds,
            simulate: &run,
        };
        let mut pairs: [Pair; PAIRS] =
            std::array::from_fn(|i| Pair::new(dynamics.start(), key | i as u64));
        let choice = funded(&trial, &mut pairs, LIMIT)?;
        // No future observations are available to funded(). Complete the original
        // sample only for the audit and the two-trajectory comparison.
        for pair in &mut pairs {
            while !pair.done() {
                assert!(pair.step(&trial, usize::MAX)?);
            }
        }
        let first = complete(pairs.first_chunk::<2>().ok_or("missing pair")?)?;
        let full = complete(&pairs)?;
        assert!(choice.low <= full.0 && full.0 <= choice.high);
        assert!(choice.work.calls <= full.1 && first.1 <= LIMIT);
        if choice.low <= 0. && choice.high > 0. {
            assert!(choice.work.calls >= LIMIT - 1);
        }
        (choice, first, full)
    };
    let w = choice.work;
    println!(
        "{panel},{task:?},{seed},{key},{trust},{},{slots},{},{},{},{changed},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        a.draws + b.draws,
        short.work.initial_rows,
        short.work.recurrent_rows,
        long.work.recurrent_rows,
        w.calls,
        w.shared,
        w.checks,
        w.enclosed,
        w.backed,
        choice.low,
        choice.point,
        choice.high,
        two.0,
        two.1,
        two.2,
        full.0,
        full.1,
        full.2,
        short.score(&scenario.task)?,
        long.score(&scenario.task)?,
        moves(&short.policy)?,
        moves(&long.policy)?
    );
    Ok(())
}

#[test]
#[ignore = "generate all 1536 paired-tail fits and their independent audit continuations"]
fn reproduce() -> Result<()> {
    // Start the CSV on its own line even with the test harness prefix.
    println!();
    println!(concat!(
        "panel,task,seed,key,trust,draws,slots,roots,rows8,rows128,changes,calls,shared,checks,",
        "enclosed,backed,low,point,high,two,two_calls,two_shared,full,full_calls,full_shared,j8,j128,short,long"
    ));
    let positive = Bounds::new((0., 1.), STEPS);
    let negative = Bounds::new((-100., 0.), STEPS);
    panels(9730, |p, t, s, k| {
        record(
            p,
            t,
            s,
            k,
            if t == Task::Cliff {
                &negative
            } else {
                &positive
            },
        )
    })
}

mod tests;
