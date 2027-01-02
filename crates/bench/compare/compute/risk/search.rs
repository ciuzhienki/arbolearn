//! Run paired portable UCT sessions with a primitive budget at each state.

use super::evidence::{Counts, empty, posterior};
use super::task::{DEPTH, PENALTY, Sample, Step, Task};
use arbolearn::{
    game::Player,
    rng::Rng,
    sampled::{Config, Game, Outcome, Session, Turn},
    utility::Backup,
};
use std::cell::Cell;

#[derive(Clone, Copy)]
pub enum Mode {
    Fixed(usize),
    Adaptive,
    Uncertain,
}

#[derive(Clone, Copy, Default)]
struct Trace {
    calls: usize,
    reward: f64,
    first: Option<(usize, Step)>,
}

struct World<'a> {
    task: Task,
    state: usize,
    sample: &'a Sample<'a>,
    rng: Rng,
    trace: &'a Cell<Trace>,
    limit: usize,
    edge: Option<Backup<f64>>,
}

impl Game for World<'_> {
    type Action = usize;
    type Utility = f64;
    type Key = (usize, usize);

    fn turn(&self) -> Turn<f64> {
        if self.trace.get().calls == self.limit || self.state == self.task.live() {
            Turn::Terminal(0.)
        } else {
            Turn::Decision(0)
        }
    }

    fn information(&self, _: Player) -> Self::Key {
        (self.state, self.trace.get().calls)
    }

    fn action_count(&self, _: Player) -> usize {
        self.task.count(self.state)
    }

    fn action(&self, _: Player, slot: usize) -> usize {
        slot
    }

    fn play(&mut self, actions: &[usize]) {
        let [action] = *actions else { unreachable!() };
        let mut t = self.trace.get();
        let step = self.task.execute(
            self.state,
            action,
            self.limit - t.calls,
            self.sample,
            &mut self.rng,
        );
        t.calls += step.duration;
        t.reward += step.reward();
        t.first.get_or_insert((action, step));
        self.trace.set(t);
        self.state = step.dest;
        self.edge = Some(Backup {
            reward: step.reward(),
            discount: 1.,
        });
    }

    fn last_transition(&self) -> Option<Backup<f64>> {
        self.edge
    }
}

#[derive(Default, Clone, Copy)]
pub struct Ledger {
    pub probes: usize,
    pub calls: usize,
    pub full: usize,
    pub visits: usize,
    pub tail: usize,
    pub skills: usize,
    pub skill_calls: usize,
    pub delayed: usize,
    pub switches: usize,
}

impl Ledger {
    fn record(&mut self, command: usize, task: Task, step: Step) {
        if command == task.primitives() {
            self.skills += 1;
            self.skill_calls += step.duration;
            self.delayed += usize::from(step.fell && step.duration > 1);
        }
    }

    pub fn used(self) -> usize {
        self.calls + self.full + self.tail
    }
}

pub struct Evidence {
    pub ledger: Ledger,
    pub online: Vec<Counts>,
    probe_exits: Vec<bool>,
    vote: Outcome<usize>,
}

impl Evidence {
    pub fn best(&self) -> usize {
        self.vote.best().unwrap()
    }

    pub fn whole(&self) -> usize {
        let mut filtered = self.vote.clone();
        filtered.policy.retain(|v| self.online[v.action].hits == 0);
        filtered.best().unwrap_or_else(|| self.best())
    }

    pub fn safest(&self) -> usize {
        let (a, risk) = self
            .online
            .iter()
            .enumerate()
            .map(|(a, x)| (a, x.risk()))
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap();
        let mut filtered = self.vote.clone();
        filtered
            .policy
            .retain(|v| self.online[v.action].risk() <= risk + 0.01);
        filtered.best().unwrap_or(a)
    }

    // The exit signal in the previous study excluded UCT visits. The fall mask included them.
    pub fn restrictions(
        &self,
        task: Task,
        s: usize,
        setup: &[Counts],
        variation: bool,
    ) -> [usize; 4] {
        let best = self.safest();
        let can_leave = |a: usize| self.probe_exits[a] || setup[a].exit(s);
        let fell = |a: usize| setup[a].hits + self.online[a].hits > 0;
        let mut exits = (0..task.primitives()).filter(|&a| can_leave(a) && !fell(a));
        if best < task.primitives()
            && !can_leave(best)
            && let Some(exit) = exits.next()
            && exits.next().is_none()
        {
            return [
                best,
                exit,
                if fell(best) { exit } else { best },
                if variation { exit } else { best },
            ];
        }
        [best; 4]
    }
}

#[derive(Default)]
struct Spread {
    mean: f64,
    sum: f64,
}

impl Spread {
    fn update(&mut self, value: f64, visits: usize) {
        let change = value - self.mean;
        self.mean += change / visits as f64;
        self.sum += change * (value - self.mean);
    }

    fn search(&self, cost: Ledger) -> f64 {
        ((self.sum + PENALTY.powi(2)) / ((cost.visits + 1) * cost.full) as f64).sqrt()
    }
}

pub struct Root<'a> {
    pub task: Task,
    pub state: usize,
    pub sample: &'a Sample<'a>,
    pub seed: u64,
    pub cap: usize,
}

impl Root<'_> {
    fn request(&self, data: &[Counts], mode: Mode, cost: Ledger, spread: &Spread) -> Option<usize> {
        let duration = |a| self.task.duration(self.state, a);
        let remaining = self.cap - cost.used();
        let next = match mode {
            Mode::Fixed(quarters) => {
                (4 * cost.calls < self.cap * quarters).then_some(cost.probes % data.len())
            }
            Mode::Adaptive => {
                if cost.calls >= self.cap / 2 {
                    return None;
                }
                data.iter()
                    .enumerate()
                    .filter(|(_, c)| c.hits == 0 && c.n < self.cap / 12 + 6)
                    .min_by_key(|(_, c)| c.n)
                    .map(|(a, _)| a)
            }
            Mode::Uncertain => {
                if cost.visits == 0 {
                    return None;
                }
                let upper = data
                    .iter()
                    .map(|c| {
                        let (p, sd) = posterior(c.n, c.hits);
                        p + sd
                    })
                    .fold(1., f64::min);
                let mut best = spread.search(cost);
                let mut command = None;
                for (a, c) in data.iter().enumerate() {
                    let (p, sd) = posterior(c.n, c.hits);
                    let calls = if c.n > 0 {
                        c.calls as f64 / c.n as f64
                    } else {
                        duration(a) as f64
                    };
                    let score = PENALTY * sd / calls.sqrt();
                    if p - sd <= upper && score > best && duration(a) <= remaining {
                        best = score;
                        command = Some(a);
                    }
                }
                return command;
            }
        }?;
        (remaining >= duration(next) + DEPTH).then_some(next)
    }

    pub fn run(&self, mode: Mode) -> Evidence {
        assert!(self.cap >= DEPTH);
        let mut data = empty(self.task, self.state);
        let mut probe_exits = vec![false; data.len()];
        let mut source = Rng::new(self.seed ^ 0x4155_4449_5453);
        let mut streams: Vec<_> = (0..data.len())
            .map(|_| Rng::new(source.next_u64()))
            .collect();
        let mut cost = Ledger::default();
        let mut spread = Spread::default();
        let trace = Cell::new(Trace::default());
        let config = Config {
            simulations: self.cap as u32,
            seed: self.seed,
            max_depth: DEPTH as u32,
            ..Config::default()
        };
        let mut session = Session::new_portable(0, config).unwrap();
        let limit = Cell::new(DEPTH);
        let mut world = |rng: &mut Rng| World {
            task: self.task,
            state: self.state,
            sample: self.sample,
            rng: Rng::new(rng.next_u64()),
            trace: &trace,
            limit: limit.get(),
            edge: None,
        };
        let mut last_probe = None;
        while self.cap - cost.used() >= DEPTH {
            let probe = self.request(&data, mode, cost, &spread);
            cost.switches += usize::from(last_probe.is_some_and(|last| last != probe.is_some()));
            last_probe = Some(probe.is_some());
            let (a, step) = if let Some(a) = probe {
                let step = self.task.execute(
                    self.state,
                    a,
                    self.cap - cost.used(),
                    self.sample,
                    &mut streams[a],
                );
                cost.calls += step.duration;
                cost.probes += 1;
                probe_exits[a] |= !step.fell && step.dest != self.state;
                (a, step)
            } else {
                trace.set(Trace::default());
                assert_eq!(session.rollouts(1, &mut world).unwrap(), 1);
                let row = trace.get();
                assert!((1..=DEPTH).contains(&row.calls));
                cost.full += row.calls;
                cost.visits += 1;
                spread.update(row.reward, cost.visits);
                row.first.unwrap()
            };
            cost.record(a, self.task, step);
            data[a].add(step);
        }
        let vote = session.outcome().expect("at least one full simulation");
        assert_eq!(session.completed() as usize, cost.visits);
        // Censor every tail sample before it starts, including any lucky early goal. Only the frozen vote above survives.
        while cost.used() < self.cap {
            trace.set(Trace::default());
            limit.set(self.cap - cost.used());
            assert_eq!(session.rollouts(1, &mut world).unwrap(), 1);
            let n = trace.get().calls;
            assert!((1..=limit.get()).contains(&n));
            cost.tail += n;
        }
        assert_eq!(cost.used(), self.cap);
        assert_eq!(
            data.iter().map(|row| row.n).sum::<usize>(),
            cost.visits + cost.probes
        );
        Evidence {
            ledger: cost,
            online: data,
            vote,
            probe_exits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::task::Law;
    use super::*;

    #[test]
    fn a_lucky_early_goal_in_the_final_fragment_cannot_vote() {
        let law = Law {
            task: Task::Bridge,
            level: 0.,
        };
        let root = Root {
            task: law.task,
            state: 17,
            sample: &|s, a, r| law.sample(s, a, r),
            seed: 27,
            cap: DEPTH,
        };
        let outcome = root.run(Mode::Fixed(0));
        assert_eq!(outcome.ledger.visits, 1);
        assert_eq!(outcome.ledger.used(), DEPTH);
        assert!(outcome.ledger.tail > 0);
        assert_eq!(outcome.vote.policy.len(), 1);
    }

    #[test]
    fn every_call_counts_including_late_failures() {
        let law = Law {
            task: Task::Bridge,
            level: 1.,
        };
        for cap in [96, 768] {
            let root = Root {
                task: law.task,
                state: 0,
                sample: &|s, a, r| law.sample(s, a, r),
                seed: 44,
                cap,
            };
            for mode in [Mode::Adaptive, Mode::Fixed(3), Mode::Uncertain] {
                let row = root.run(mode);
                assert_eq!(row.ledger.used(), cap);
                assert_eq!(row.ledger.delayed, row.online[3].n);
                assert_eq!(row.ledger.skill_calls, 16 * row.ledger.skills);
                assert!(row.ledger.visits > 0);
            }
        }
    }
}
