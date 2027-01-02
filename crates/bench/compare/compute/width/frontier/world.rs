//! The planner can inspect menus and buy transitions. Only this module has the delay key.

use arbolearn::{
    model::{Evaluator, Input, Prediction, Transition},
    rng::Rng,
};

pub const N: usize = 128;
pub const JOBS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Route,
    Queue,
}

#[derive(Clone, Copy)]
struct Point {
    key: u64,
    load: [i32; 2],
    upper: i32,
}
#[derive(Clone, Copy)]
pub struct Bid {
    next: Point,
    pub upper: i32,
    pub prior: f32,
}
pub struct Menu {
    pub left: i32,
    pub upper: i32,
    pub bids: Vec<Bid>,
}

impl Menu {
    fn new(upper: i32, left: i32, cap: i32, points: impl Iterator<Item = Point>) -> Self {
        let mut bids: Vec<_> = points
            .map(|next| Bid {
                upper: next.upper,
                next,
                prior: 0.,
            })
            .collect();
        let peak = bids.iter().map(|e| e.upper).max().unwrap_or(0);
        for b in &mut bids {
            b.prior = (f64::from(b.upper - peak) / f64::from(cap)).exp() as f32;
        }
        Self { upper, left, bids }
    }
}

struct Instance {
    task: Task,
    limit: i32,
    secret: u64,
    jobs: [[i32; 2]; JOBS],
    minimum: [i32; JOBS + 1],
    offers: [i32; N],
    queues: [[i32; 2]; N],
}
fn draw(rng: &mut Rng, cap: i32) -> i32 {
    (rng.next_u64() & (cap as u64 - 1)) as i32
}
impl Instance {
    fn new(task: Task, limit: i32, seed: u64) -> Self {
        assert!(matches!(limit, 2048 | 8192));
        let mut rng = Rng::new(seed);
        let offers = std::array::from_fn(|_| (rng.next_u64() >> 48) as i32);
        let mut queues = [[0; 2]; N];
        let mut jobs = [[0; 2]; JOBS];
        let mut minimum = [0; JOBS + 1];
        if task == Task::Queue {
            for loads in &mut queues {
                *loads = loads.map(|_| draw(&mut rng, limit));
            }
            for j in (0..JOBS).rev() {
                jobs[j] = [(); 2].map(|()| 1 + draw(&mut rng, limit / 2));
            }
            for (j, [a, b]) in jobs.iter().enumerate() {
                minimum[j + 1] = minimum[j] + a.min(b);
            }
        }
        Self {
            task,
            limit,
            secret: rng.next_u64(),
            offers,
            queues,
            jobs,
            minimum,
        }
    }
    fn delay(&self, key: u64) -> i32 {
        draw(&mut Rng::new(self.secret ^ key), self.limit)
    }
    fn bound(&self, [a, b]: [i32; 2], left: i32) -> i32 {
        a.max(b).max((a + b + self.minimum[left as usize] + 1) / 2)
    }
    fn root(&self) -> Menu {
        let depth = match self.task {
            Task::Route => 5,
            Task::Queue => JOBS as i32 + 1,
        };
        Menu::new(
            0,
            depth,
            self.limit,
            (0..N).map(|a| {
                let load = self.queues[a];
                Point {
                    key: (N + a) as u64,
                    load,
                    upper: self.offers[a] - self.bound(load, depth - 1),
                }
            }),
        )
    }
    fn next(&self, mut p: Point, left: i32) -> Menu {
        let cost = self.delay(p.key);
        let size = match self.task {
            Task::Route => {
                p.upper -= cost;
                4
            }
            Task::Queue => {
                let was = self.bound(p.load, left);
                if p.key < (2 * N) as u64 {
                    p.load[0] += cost;
                    p.load[1] += cost;
                } else {
                    p.load[(p.key & 1) as usize] += cost;
                }
                p.upper += was - self.bound(p.load, left);
                2
            }
        };
        let n = if left == 0 { 0 } else { size };
        Menu::new(
            p.upper,
            left,
            self.limit,
            (0..n).map(|action| {
                let mut q = p;
                q.key = p.key * size as u64 + action as u64;
                match self.task {
                    Task::Route => q.upper -= action as i32 * self.limit / 8,
                    Task::Queue => {
                        q.load[action] += self.jobs[(left - 1) as usize][action];
                        q.upper += self.bound(p.load, left) - self.bound(q.load, left - 1);
                    }
                }
                assert!(q.upper <= p.upper);
                q
            }),
        )
    }
}

pub struct Model {
    case: Instance,
    pub loss: i32,
    menus: Vec<Menu>,
    pub opened: u128,
    pub slots: usize,
    pub terminals: usize,
}
impl Model {
    pub fn new(task: Task, cap: i32, seed: u64) -> Self {
        let case = Instance::new(task, cap, seed);
        let root = case.root();
        let loss = match task {
            Task::Route => 3 * cap / 8,
            Task::Queue => 3 * cap / 16,
        };
        Self {
            case,
            menus: vec![root],
            loss,
            opened: 0,
            slots: N,
            terminals: 0,
        }
    }
    pub fn limit(&self) -> i32 {
        self.case.limit
    }
    pub fn rows(&self) -> usize {
        self.menus.len() - 1
    }
    pub fn menu(&self, handle: usize) -> &Menu {
        &self.menus[handle]
    }
    pub fn pay(&mut self, parent: usize, a: usize) -> usize {
        let node = self.menu(parent);
        let offered = node.bids[a];
        let next = self.case.next(offered.next, node.left - 1);
        assert!(next.upper <= offered.upper);
        if parent == 0 {
            self.opened |= 1u128 << a;
        }
        self.slots += next.bids.len();
        self.terminals += usize::from(next.left == 0);
        self.menus.push(next);
        self.rows()
    }
    pub fn predict(&self, h: usize) -> Prediction<usize, usize, f64> {
        let menu = self.menu(h);
        if menu.left == 0 {
            return Prediction::Terminal(0.);
        }
        let base = if h == 0 {
            menu.bids.iter().map(|b| b.upper).max().unwrap()
        } else {
            0
        };
        Prediction::Decision {
            handle: h,
            player: 0,
            value: f64::from(base - menu.left * self.loss),
            actions: (0..menu.bids.len()).collect(),
            priors: menu.bids.iter().map(|b| b.prior).collect(),
        }
    }
}
impl Evaluator<usize, usize, f64> for Model {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        for input in batch {
            let h = self.pay(input.parent, input.action);
            out.push(Transition {
                reward: f64::from(self.menu(h).upper - self.menu(input.parent).upper),
                discount: 1.,
                child: self.predict(h),
            });
        }
    }
}

// Exhaustive scoring uses raw rewards and final loads, never the planner's estimates or bounds.
fn tail(c: &Instance, key: u64, left: usize, load: [i32; 2], count: &mut usize) -> i32 {
    if left == 0 {
        return -load[0].max(load[1]);
    }
    match c.task {
        Task::Route => (0..4)
            .map(|j| {
                let k = 4 * key + j;
                *count += 1;
                tail(c, k, left - 1, load, count) - c.delay(k) - j as i32 * c.limit / 8
            })
            .max()
            .unwrap(),
        Task::Queue => (0..2)
            .map(|j| {
                let k = 2 * key + j as u64;
                *count += 1;
                let mut now = load;
                now[j] += c.jobs[left - 1][j] + c.delay(k);
                tail(c, k, left - 1, now, count)
            })
            .max()
            .unwrap(),
    }
}
pub fn labels(task: Task, cap: i32, seed: u64) -> [i32; N] {
    let c = Instance::new(task, cap, seed);
    let left = if task == Task::Route { 4 } else { JOBS };
    let mut count = 0;
    let scores = std::array::from_fn(|a| {
        let key = (N + a) as u64;
        count += 1;
        c.offers[a] - c.delay(key) + tail(&c, key, left, c.queues[a], &mut count)
    });
    assert_eq!(count, if task == Task::Route { 43648 } else { 32640 });
    scores
}

#[cfg(test)]
mod tests {
    use super::*;
    fn descend(c: &Instance, m: &Menu, a: usize) -> i32 {
        let child = c.next(m.bids[a].next, m.left - 1);
        assert!(child.upper <= m.bids[a].upper);
        (0..child.bids.len())
            .map(|i| descend(c, &child, i))
            .max()
            .unwrap_or(child.upper)
    }
    #[test]
    fn actual_objectives() {
        for task in [Task::Route, Task::Queue] {
            for limit in [2048, 8192] {
                let c = Instance::new(task, limit, 39);
                let root = c.root();
                assert_eq!(
                    labels(task, limit, 39),
                    std::array::from_fn(|a| descend(&c, &root, a))
                );
            }
        }
    }
}
