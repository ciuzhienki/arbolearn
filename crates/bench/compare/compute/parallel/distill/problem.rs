//! Eight public offers, known throughout each trajectory.
use super::{Result, draw};
use arbolearn::{
    driver::{self, Uniform},
    game::Game,
    search::{Config, Noise, Search, Spec, Statistics},
};
use std::cell::Cell;

pub const N: usize = 8;
const K: i32 = 1 << 20;
pub type Counts = [u64; 7];

#[derive(Clone, Copy)]
pub struct Path {
    pub storage: bool,
    size: [usize; N],
    value: [i32; N],
}

#[derive(Clone, Copy)]
pub struct State<'a> {
    pub path: &'a Path,
    pub t: usize,
    pub stock: usize,
}

impl Path {
    pub fn new(storage: bool, seed: u64, index: usize, shift: bool) -> Self {
        let random = |j| draw(seed, 16 * index + j);
        let size = std::array::from_fn(|j| 1 + (5. * random(2 * j)) as usize);
        let mut value = std::array::from_fn(|j| 1 + (f64::from(K) * random(2 * j + 1)) as i32);
        if shift {
            if storage {
                for i in 1..N {
                    value[i] = (3 * value[i - 1] + value[i]) / 4;
                }
            } else {
                for i in 0..N {
                    value[i] = (5 * value[i] + size[i] as i32 * K) / 10;
                }
            }
        }
        Self {
            storage,
            size,
            value,
        }
    }
    pub fn capacity(&self) -> usize {
        if self.storage { 3 } else { 8 }
    }
    pub fn start(&self) -> State<'_> {
        State {
            path: self,
            t: 0,
            stock: if self.storage { 1 } else { 8 },
        }
    }

    pub fn solve(&self, work: &mut Counts) -> [[usize; 9]; N] {
        let mut choices = [[0; 9]; N];
        let mut v = [0; 9];
        for t in (0..N).rev() {
            let mut next = [0; 9];
            for stock in 0..=self.capacity() {
                let state = State {
                    path: self,
                    t,
                    stock,
                };
                next[stock] = i32::MIN;
                for a in 0..3 {
                    if state.legal(a) {
                        let (r, s) = state.step(a);
                        work[1] += 1;
                        let q = r + v[s.stock];
                        if q > next[stock] {
                            choices[t][stock] = a;
                            next[stock] = q;
                        }
                    }
                }
            }
            v = next;
        }
        choices
    }
}

impl State<'_> {
    pub fn legal(self, a: usize) -> bool {
        match a {
            0 => true,
            1 if self.path.storage => self.stock < 3,
            1 => self.stock >= self.path.size[self.t],
            2 => self.path.storage && self.stock > 0,
            _ => false,
        }
    }

    pub fn step(self, a: usize) -> (i32, Self) {
        let p = self.path.value[self.t];
        let (r, stock) = match a {
            0 => (0, self.stock),
            1 if self.path.storage => (-4 * p, self.stock + 1),
            1 => (4 * p, self.stock - self.path.size[self.t]),
            2 => (3 * p, self.stock - 1),
            _ => unreachable!(),
        };
        (
            r,
            Self {
                t: self.t + 1,
                stock,
                ..self
            },
        )
    }

    pub fn best<T: PartialOrd>(self, mut score: impl FnMut(usize) -> T) -> usize {
        let (mut action, mut high) = (0, score(0));
        for a in 1..3 {
            if self.legal(a) {
                let q = score(a);
                if q > high {
                    action = a;
                    high = q;
                }
            }
        }
        action
    }

    pub fn features(self) -> [f32; 18] {
        let mut x = [0.; 18];
        x[0] = self.stock as f32 / self.path.capacity() as f32;
        x[1] = (N - self.t) as f32 / N as f32;
        for j in self.t..N {
            x[2 + j - self.t] = self.path.value[j] as f32 / K as f32;
            if !self.path.storage {
                x[10 + j - self.t] = self.path.size[j] as f32 / 5.;
            }
        }
        x
    }

    pub fn greedy(self) -> usize {
        if self.path.storage {
            if self.stock > 0 { 2 } else { 0 }
        } else {
            usize::from(self.legal(1))
        }
    }

    pub fn improve(self, work: &mut Counts) -> usize {
        self.best(|a| {
            let (mut total, mut state) = self.step(a);
            work[1] += 1;
            while state.t < N {
                let (r, next) = state.step(state.greedy());
                total += r;
                state = next;
                work[1] += 1;
            }
            total
        })
    }
}

#[derive(Clone)]
pub struct Position<'a>(State<'a>, &'a Cell<Counts>);

impl Game for Position<'_> {
    type Action = usize;
    type Utility = f64;
    const REWARDS: bool = true;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<usize>) {
        if self.0.t < N {
            out.extend((0..3).filter(|&a| self.0.legal(a)));
        }
    }
    fn play(&mut self, action: usize) {
        let mut n = self.1.get();
        n[1] += 1;
        self.1.set(n);
        self.0 = self.0.step(action).1;
    }
    fn reward(&self, action: usize) -> (f64, f64) {
        let mut n = self.1.get();
        n[2] += 1;
        self.1.set(n);
        (f64::from(self.0.step(action).0) / f64::from(32 * K), 1.)
    }
    fn outcome(&self) -> Option<f64> {
        (self.0.t == N).then_some(0.)
    }
}

pub fn tree<'a>(state: State<'a>, counts: &'a Cell<Counts>) -> Search<Position<'a>> {
    Search::new(Position(state, counts), Config::default())
}

pub fn action(
    search: &mut Search<Position<'_>>,
    counts: &Cell<Counts>,
    keep: bool,
) -> Result<usize> {
    let mut spec = Spec::halving(if keep { 64 } else { 16 });
    spec.noise = Noise::Zero;
    if keep {
        spec.statistics = Statistics::Keep;
    }
    search.begin(spec)?;
    driver::single(search, &mut Uniform, 1, || false)?;
    let out = search.outcome();
    let mut n = counts.get();
    n[0] += 1;
    n[3] += out.visits().1;
    for (_, hits, _) in out.visit_counts() {
        n[4] += 1;
        n[5] += u64::from(hits > 0);
    }
    n[6] = n[6].max(out.node_count() as u64);
    counts.set(n);
    Ok(out.played_action().ok_or("no search decision")?)
}
