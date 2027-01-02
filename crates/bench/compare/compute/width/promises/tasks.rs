//! Two deterministic models. Costs and payoffs stay integral outside search.
use arbolearn::{
    model::{Evaluator, Input, Prediction, Transition},
    rng::Rng,
    utility::ZeroSum,
};

pub const N: usize = 16;
pub type Point = (i32, i32, i32);
pub type State = (u64, u64);
pub type Row = Prediction<State, u8, ZeroSum>;

pub struct Case {
    pub route: Option<[Point; N + 1]>,
    pub start: State,
}

#[derive(Default)]
pub struct Work {
    pub rows: u32,
    pub steps: u32,
    pub simulated: u32,
    pub probes: u32,
}

impl std::fmt::Display for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{},{},{},{}",
            self.rows, self.steps, self.simulated, self.probes
        )
    }
}

pub fn align(x: u64) -> bool {
    [1, 6, 7, 8].into_iter().any(|d| {
        let pairs = x & (x >> d);
        pairs & (pairs >> (2 * d)) != 0
    })
}

pub fn bit(used: u64, column: u8) -> u64 {
    let shift = 7 * column;
    (used + (1 << shift)) & (63 << shift)
}

fn position(rng: &mut Rng) -> State {
    'restart: for _ in 0..100_000 {
        let mut player = 0;
        let mut other = 0;
        for _ in 0..26 {
            let drops: Vec<_> = (0..7)
                .map(|c| bit(player | other, c))
                .filter(|&v| v != 0 && !align(player | v))
                .collect();
            let Some(i) = rng.index(drops.len()) else {
                continue 'restart;
            };
            (player, other) = (other, player | drops[i]);
        }
        let mut legal = 0;
        for c in 0..7 {
            let v = bit(player | other, c);
            if v != 0 {
                legal += 1;
                if align(player | v) || align(other | v) {
                    continue 'restart;
                }
            }
        }
        if legal >= 4 {
            return (player, other);
        }
    }
    panic!("quiet opening limit");
}

pub fn distance(x: Point, y: Point) -> i32 {
    (x.0 - y.0).abs() + (x.1 - y.1).abs()
}

impl Case {
    pub fn new(route: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        if !route {
            return Self {
                route: None,
                start: position(&mut rng),
            };
        }
        let mut points = [(64, 64, 0); N + 1];
        for i in 0..N {
            loop {
                let x = rng.index(128).unwrap() as i32;
                let y = rng.index(128).unwrap() as i32;
                if !points.iter().any(|&p| p.0 == x && p.1 == y) {
                    points[i] = (x, y, 1 + rng.index(9).unwrap() as i32);
                    break;
                }
            }
        }
        Self {
            route: Some(points),
            start: ((1 << N) - 1, N as u64),
        }
    }

    pub fn unit(&self) -> f64 {
        if self.route.is_some() { 1048576. } else { 1. }
    }

    pub fn actor(&self, s: State) -> u8 {
        if self.route.is_some() {
            0
        } else {
            ((s.0 | s.1).count_ones() % 2) as u8
        }
    }

    pub fn end(&self, s: State) -> Option<i32> {
        if self.route.is_some() {
            return (s.0 == 0).then_some(0);
        }
        if align(s.0) {
            Some(1)
        } else if align(s.1) {
            Some(-1)
        } else {
            ((s.0 | s.1).count_ones() == 42).then_some(0)
        }
    }

    pub fn actions(&self, s: State) -> Vec<u8> {
        if self.route.is_some() {
            (0..N as u8).filter(|a| s.0 & (1 << a) != 0).collect()
        } else {
            (0..7).filter(|&c| bit(s.0 | s.1, c) != 0).collect()
        }
    }

    pub fn step(&self, s: State, a: u8) -> (State, i32) {
        if let Some(p) = &self.route {
            assert_ne!(s.0 & (1 << a), 0);
            let w: i32 = (0..N).filter(|i| s.0 & (1 << i) != 0).map(|i| p[i].2).sum();
            return (
                (s.0 ^ (1 << a), a.into()),
                -w * distance(p[s.1 as usize], p[a as usize]),
            );
        }
        let v = bit(s.0 | s.1, a);
        assert_ne!(v, 0);
        if self.actor(s) == 0 {
            ((s.0 | v, s.1), 0)
        } else {
            ((s.0, s.1 | v), 0)
        }
    }

    pub fn order(&self, s: State, rich: bool, work: &mut Work) -> Vec<u8> {
        let mut moves = self.actions(s);
        if let Some(p) = &self.route {
            work.probes += moves.len() as u32;
            let mut dist = [0; N];
            for &a in &moves {
                dist[a as usize] = distance(p[s.1 as usize], p[a as usize]);
            }
            moves.sort_unstable_by(|&a, &b| {
                let weight = |c: u8| if rich { p[c as usize].2 } else { 1 };
                (dist[a as usize] * weight(b))
                    .cmp(&(dist[b as usize] * weight(a)))
                    .then(a.cmp(&b))
            });
        } else {
            let (me, them) = if self.actor(s) == 0 { s } else { (s.1, s.0) };
            let mut risk = [0; 7];
            if rich {
                for &a in &moves {
                    let next = me | bit(me | them, a);
                    work.probes += 1;
                    risk[a as usize] = if align(next) {
                        0
                    } else if (0..7).any(|b| {
                        let v = bit(next | them, b);
                        work.probes += u32::from(v != 0);
                        v != 0 && align(them | v)
                    }) {
                        2
                    } else {
                        1
                    };
                }
            }
            moves.sort_unstable_by_key(|&a| (risk[a as usize], a.abs_diff(3), a));
        }
        moves
    }

    pub fn forecast(
        &self,
        mut s: State,
        rich: bool,
        work: &mut Work,
        mut trace: Option<&mut Vec<u8>>,
    ) -> i32 {
        let mut sum = 0;
        loop {
            if let Some(x) = self.end(s) {
                return sum + x;
            }
            let a = self.order(s, rich, work)[0];
            if let Some(line) = &mut trace {
                line.push(a);
            }
            work.simulated += 1;
            let (child, reward) = self.step(s, a);
            sum += reward;
            s = child;
        }
    }
}

pub struct Model<'a> {
    pub case: &'a Case,
    pub prior: bool,
    pub rich: bool,
    pub work: Work,
}

impl Model<'_> {
    pub fn row(&mut self, handle: State) -> Row {
        self.work.rows += 1;
        if let Some(y) = self.case.end(handle) {
            return Prediction::Terminal(ZeroSum(y as f64));
        }
        let actions = self.case.actions(handle);
        let mut priors = vec![1.; actions.len()];
        if self.prior {
            for (rank, a) in self
                .case
                .order(handle, true, &mut self.work)
                .into_iter()
                .enumerate()
            {
                priors[actions.binary_search(&a).unwrap()] = (16 >> rank.min(4)) as f32;
            }
        }
        let value = ZeroSum(
            self.case.forecast(handle, self.rich, &mut self.work, None) as f64 / self.case.unit(),
        );
        Prediction::Decision {
            handle,
            actions,
            priors,
            value,
            player: self.case.actor(handle),
        }
    }
}

impl Evaluator<State, u8, ZeroSum> for Model<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<State, u8>],
        out: &mut Vec<Transition<State, u8, ZeroSum>>,
    ) {
        let [input] = batch else {
            panic!("serial requests only")
        };
        self.work.steps += 1;
        let (s, r) = self.case.step(input.parent, input.action);
        out.push(Transition {
            reward: ZeroSum(r as f64 / self.case.unit()),
            discount: 1.,
            child: self.row(s),
        });
    }
}
