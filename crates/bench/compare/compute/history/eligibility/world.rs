//! Only the environment sees the second ticket. The learner receives one successor and one reward.

use crate::model::*;

pub struct World {
    pub actions: usize,
    pub menu: Vec<Vec<usize>>,
    pub x: Vec<Vec<f32>>,
    pub initial: Vec<f32>,
}

impl World {
    pub fn start(&self) -> usize {
        if self.actions == 4 { 0 } else { 6 }
    }

    // Reward in cents. A hole or goal has an empty menu.
    pub fn outcome(&self, s: usize, a: usize, ticket: u8) -> (usize, i32) {
        if self.actions == 4 {
            let next = match (a + usize::from(ticket) + 3) % 4 {
                0 if !s.is_multiple_of(4) => s - 1,
                1 if s < 12 => s + 4,
                2 if s % 4 != 3 => s + 1,
                3 if s >= 4 => s - 4,
                _ => s,
            };
            (next, i32::from(next == 15) * 100)
        } else {
            let demand = match ticket {
                0..=1 => 0,
                2..=6 => 1,
                7..=13 => 2,
                14..=17 => 3,
                18..=19 => 4,
                _ => unreachable!(),
            };
            let sold = (s + a).min(demand);
            let left = s + a - sold;
            let cost = 55 * a + 15 * left + 30 * (demand - sold) + 20 * usize::from(a != 0);
            (left, (100 * sold) as i32 - cost as i32)
        }
    }

    pub fn scores(&self, w: &[f32], s: usize, table: bool, out: &mut [f32; 5]) -> Option<Features> {
        let h = if table {
            [0.; WIDTH]
        } else {
            hidden(w, &self.x[s])?
        };
        for &a in &self.menu[s] {
            let q = if table {
                w[s * self.actions + a]
            } else {
                head(w, &h, self.x.len(), a, self.actions)
            };
            if !q.is_finite() {
                return None;
            }
            out[a] = q;
        }
        Some(h)
    }

    pub fn winner(&self, s: usize, q: &[f32; 5]) -> usize {
        let menu = &self.menu[s];
        menu[1..]
            .iter()
            .fold(menu[0], |best, &a| if q[a] > q[best] { a } else { best })
    }

    pub fn bootstrap(&self, model: &Model, s: usize, qs: &mut [f32; 5]) -> Option<f32> {
        self.scores(&model.w, s, model.arm == Arm::Table, qs)?;
        let a = self.winner(s, qs);
        if model.arm == Arm::H100 {
            let h = hidden(&model.target, &self.x[s])?;
            let y = head(&model.target, &h, self.x.len(), a, self.actions);
            y.is_finite().then_some(y)
        } else {
            Some(qs[a])
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub model: Model,
    pub state: usize,
    pub step: usize,
    pub sum: Vec<f64>,
    pub reads: u8,
}

impl Fit {
    pub fn new(world: &World, arm: Arm, eta: f32) -> Self {
        let w = if arm == Arm::Table {
            vec![0.; world.menu.len() * world.actions]
        } else {
            world.initial.clone()
        };
        Self {
            state: world.start(),
            step: 0,
            sum: vec![0.; w.len()],
            reads: 0,
            model: Model::new(arm, eta, w),
        }
    }

    // Pack action, greedy winner, clipping event, and step cap into one byte.
    pub fn advance(
        &mut self,
        world: &World,
        event: &[u8],
        g: &mut [f32],
        book: &mut Book,
    ) -> Result<(), u8> {
        let s = self.state;
        let table = self.model.arm == Arm::Table;
        let mut q = [0.; 5];
        let h = world.scores(&self.model.w, s, table, &mut q).ok_or(1)?;
        let winner = world.winner(s, &q);
        let row = &world.menu[s];
        let a = if event[0] == 255 {
            winner
        } else {
            row[usize::from(event[0]) % row.len()]
        };
        let current = q[a];
        book.path.push((a + 8 * winner) as u8);
        let flag = book.path.last_mut().unwrap();
        let (next, cents) = world.outcome(s, a, event[1]);
        let terminal = world.menu[next].is_empty();
        self.state = if terminal { world.start() } else { next };
        book.reward += cents;
        let reward = cents as f32 / 100.;
        let target = if terminal {
            reward
        } else {
            reward + GAMMA * world.bootstrap(&self.model, next, &mut q).ok_or(2)?
        };
        let delta = target - current;
        if !target.is_finite() || !delta.is_finite() {
            return Err(3);
        }
        *flag |= u8::from(delta.abs() > 1.) << 6;
        let cap = if table {
            self.model.table_step(s * world.actions + a, delta)
        } else {
            gradient(&self.model.w, &world.x[s], &h, a, world.actions, g);
            self.model
                .update(self.step + 1, g, delta, terminal || a != winner)
        }
        .ok_or(4)?;
        *flag |= u8::from(cap) << 7;
        self.step += 1;
        Ok(())
    }

    pub fn sample(&mut self) {
        for (sum, &x) in self.sum.iter_mut().zip(&self.model.w) {
            *sum += f64::from(x);
        }
        self.reads += 1;
    }

    pub fn export(&mut self) -> Vec<f32> {
        assert_eq!(self.reads, 9);
        let data = self.sum.iter().map(|v| (v / 9.) as f32).collect();
        self.sum.fill(0.);
        self.reads = 0;
        data
    }
}

#[derive(Default, Clone, PartialEq, Debug)]
pub struct Book {
    pub path: Vec<u8>,
    pub reward: i32,
}
