//! Evaluate frozen commands. The only online use of probabilities is in the fitted planner.

use crate::observation::{BASE, DELAY, Model};
use crate::policy::{FAST, TIMES, Table, Task};

#[derive(Default, Clone, Copy, Debug)]
pub struct Score {
    pub goal: f64,
    pub any: f64,
    pub repeat: f64,
    pub two: f64,
    pub shortfall: f64,
    pub ticks: f64,
    pub partial: f64,
    pub cut: f64,
    pub idle: f64,
    pub reset: f64,
    pub issues: f64,
}

impl Score {
    pub fn reward(self) -> f64 {
        -(self.ticks + 99. * (self.any + self.repeat))
    }
    pub fn fields(self) -> [f64; 12] {
        [
            self.reward(),
            self.goal,
            self.any,
            self.repeat,
            self.two,
            self.shortfall,
            self.ticks,
            self.partial,
            self.cut,
            self.idle,
            self.reset,
            self.issues,
        ]
    }
    pub fn mix(self, b: Self, w: f64) -> Self {
        let combine = |a, z| (1. - w) * a + w * z;
        Self {
            goal: combine(self.goal, b.goal),
            any: combine(self.any, b.any),
            repeat: combine(self.repeat, b.repeat),
            two: combine(self.two, b.two),
            shortfall: combine(self.shortfall, b.shortfall),
            ticks: combine(self.ticks, b.ticks),
            partial: combine(self.partial, b.partial),
            cut: combine(self.cut, b.cut),
            idle: combine(self.idle, b.idle),
            reset: combine(self.reset, b.reset),
            issues: combine(self.issues, b.issues),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Occupation {
    mass: f64,
    clean: f64,
    one: f64,
}
impl Occupation {
    fn tail(self) -> f64 {
        self.mass - self.clean - self.one
    }
}

// At the end of a path with two falls, cost in excess of 200 equals elapsed ticks minus two.
// Every additional fall adds 99.
pub fn forward(task: Task, p: &Model, menu: Table) -> Score {
    let mut grid = [[Occupation::default(); 6]; TIMES];
    let mut out = Score::default();
    grid[task.limit / 2][0] = Occupation {
        mass: 1.,
        clean: 1.,
        one: 0.,
    };
    let mut stopped = 0.;
    for h in (0..=task.limit).rev().step_by(2) {
        let end = grid[h / 2][5];
        out.goal += end.mass;
        out.shortfall += end.tail() * ((task.limit - h) as f64 - 2.);
        for s in 0..5 {
            let state = grid[h / 2][s];
            if state.mass == 0. {
                continue;
            }
            if h < FAST[s] {
                let wait = state.mass * h as f64;
                out.idle += wait;
                out.ticks += wait;
                if s == 0 {
                    out.reset += wait;
                }
                stopped += state.mass;
                out.shortfall += state.tail() * (task.limit - 2) as f64;
                continue;
            }
            let j = menu.action(h, s);
            out.issues += state.mass;
            for (duration, share) in [(BASE[j], 1. - p.lag[j]), (BASE[j] + DELAY, p.lag[j])] {
                let visits = state.mass * share;
                let used = visits * h.min(duration) as f64;
                out.ticks += used;
                if s == 0 {
                    out.reset += used;
                }
                if duration > h {
                    out.cut += visits;
                    out.partial += used;
                    out.shortfall += share * state.tail() * (task.limit - 2) as f64;
                    continue;
                }
                let next = &mut grid[(h - duration) / 2];
                let hit = share * p.fall[j];
                let safe = share - hit;
                out.any += hit * state.clean;
                out.repeat += hit * (state.mass - state.clean);
                out.two += hit * state.one;
                let won = &mut next[s + 1];
                won.mass += state.mass * safe;
                won.clean += state.clean * safe;
                won.one += state.one * safe;
                let lost = &mut next[task.back(s)];
                lost.mass += state.mass * hit;
                lost.one += state.clean * hit;
            }
        }
    }
    out.shortfall += 99. * (out.repeat - out.two);
    assert!((out.goal + stopped + out.cut - 1.).abs() < 1e-8);
    assert!(out.ticks <= task.limit as f64 + 1e-8);
    out
}

#[derive(Default, Clone, Copy)]
struct Future {
    score: Score,
    after_one: f64,
    after_two: f64,
}

impl Future {
    fn mix(self, b: Self, w: f64) -> Self {
        Self {
            score: self.score.mix(b.score, w),
            after_one: self.after_one * (1. - w) + b.after_one * w,
            after_two: self.after_two * (1. - w) + b.after_two * w,
        }
    }

    fn prepend(mut self, d: f64, root: bool, fall: bool) -> Self {
        if fall {
            self.score.repeat += self.score.any;
            self.score.two = self.score.any;
            self.score.any = 1.;
            self.after_two = self.after_one;
            self.after_one = self.score.ticks;
        }
        self.after_one += d * self.score.any;
        self.after_two += d * self.score.two;
        self.score.ticks += d;
        if root {
            self.score.reset += d;
        }
        self.score.issues += 1.;
        self
    }
}

// Independently accumulate time weighted by the chance of one or two falls in a suffix.
pub fn backward(task: Task, p: &Model, menu: Table) -> Score {
    let mut values = [[Future::default(); 6]; TIMES];
    for h in (0..=task.limit).step_by(2) {
        values[h / 2][5].score.goal = 1.;
        for s in 0..5 {
            let root = s == 0;
            let finish = |cut: bool| {
                let t = h as f64;
                let score = Score {
                    ticks: t,
                    reset: if root { t } else { 0. },
                    partial: if cut { t } else { 0. },
                    idle: if cut { 0. } else { t },
                    cut: f64::from(cut),
                    issues: f64::from(cut),
                    ..Default::default()
                };
                Future {
                    score,
                    ..Default::default()
                }
            };
            // Calculate the remaining base duration directly from the menu definition.
            if h < (s..5).map(|i| BASE[2 * i + 1]).sum() {
                values[h / 2][s] = finish(false);
                continue;
            }
            let j = menu.action(h, s);
            let branch = |d: usize| {
                if d > h {
                    return finish(true);
                }
                let suffix = &values[(h - d) / 2];
                let ok = suffix[s + 1].prepend(d as f64, root, false);
                let landing = if task.checkpoint && s > 0 { s - 1 } else { 0 };
                let miss = suffix[landing].prepend(d as f64, root, true);
                ok.mix(miss, p.fall[j])
            };
            values[h / 2][s] = branch(BASE[j]).mix(branch(BASE[j] + DELAY), p.lag[j]);
        }
    }
    let root = values[task.limit / 2][0];
    let mut score = root.score;
    score.shortfall = root.after_two + 99. * score.repeat - 101. * score.two;
    score
}

pub fn checked(task: Task, p: &Model, menu: Table, audit: bool) -> Score {
    let raw = forward(task, p, menu);
    if audit {
        let other = backward(task, p, menu);
        for (x, y) in raw.fields().iter().zip(other.fields()) {
            assert!((x - y).abs() < 1e-8);
        }
    }
    raw
}

// A separate Bellman recurrence places all success value at the terminal state.
// Multiplying by the success gap avoids dividing by an almost flat slope.
fn optimum(task: Task, p: &Model, unit: f64, bonus: f64) -> f64 {
    let mut v = [[0.; 6]; TIMES];
    for h in (0..=task.limit).step_by(2) {
        v[h / 2][5] = bonus;
        for s in 0..5 {
            let lower = (s + 1..5).map(|i| BASE[2 * i + 1]).sum::<usize>();
            let mut best = f64::NEG_INFINITY;
            for j in [2 * s, 2 * s + 1] {
                if h < BASE[j] + lower {
                    continue;
                }
                let mut forecast = 0.;
                for (delay, share) in [(0, 1. - p.lag[j]), (DELAY, p.lag[j])] {
                    let d = BASE[j] + delay;
                    let mut value = -unit * (d.min(h) as f64);
                    if d <= h {
                        let next = &v[(h - d) / 2];
                        let back = if task.checkpoint {
                            s.saturating_sub(1)
                        } else {
                            0
                        };
                        value +=
                            (1. - p.fall[j]) * next[s + 1] + p.fall[j] * (next[back] - 99. * unit);
                    }
                    forecast += share * value;
                }
                best = best.max(forecast);
            }
            v[h / 2][s] = if best.is_finite() {
                best
            } else {
                -unit * h as f64
            };
        }
    }
    v[task.limit / 2][0]
}

pub fn certificate(
    task: Task,
    p: &Model,
    base: Table,
    free: Table,
    mix: &crate::policy::Blend,
) -> bool {
    let goal = forward(task, p, base).goal;
    let current = forward(task, p, free);
    if (optimum(task, p, 1., 0.) - current.reward()).abs() > 1e-8 {
        return false;
    }
    if mix.failed {
        return mix.left.policy == base && mix.right.policy == base && mix.weight == 0.;
    }
    if mix.rounds == 0 {
        return current.goal + 1.1e-10 >= goal
            && mix.left.policy == free
            && mix.right.policy == free
            && mix.weight == 0.;
    }
    let a = forward(task, p, mix.left.policy);
    let b = forward(task, p, mix.right.policy);
    let gap = b.goal - a.goal;
    if gap <= 0. || a.goal > goal + 1e-8 || b.goal < goal - 1e-8 {
        return false;
    }
    let w = (goal - a.goal) / gap;
    if (w - mix.weight).abs() * gap > 1e-10 {
        return false;
    }
    let price = a.reward() - b.reward();
    if price < -1e-8 {
        return false;
    }
    let z = a.mix(b, mix.weight);
    let bound = optimum(task, p, gap, price);
    (bound - gap * z.reward() - price * z.goal).abs() <= 1e-7 * (gap + price.abs())
}
