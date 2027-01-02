//! Observable state and the private ticket mapping in the simulator.

use crate::inputs::Dice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub t: i32,
    pub b: i32,
    pub g: i32,
    pub w: i32,
}

fn tariff(t: i32) -> (i32, i32) {
    match t {
        0..=5 => (3, 2),
        6..=8 | 17..=21 => (5, 6),
        _ => (4, 4),
    }
}

pub fn feedback(State { t, b, g, w }: State) -> usize {
    let reserve = (12 - b).div_euclid(4).clamp(-2, 2);
    (tariff(t).0 + w + reserve).clamp(g - 1, g + 1).clamp(0, 7) as usize
}

pub struct World {
    q: u16,
    map: [[u16; 512]; 2],
    pub calls: usize,
    pub failures: usize,
    pub spikes: usize,
    pub hits: usize,
    pub early: usize,
    start: Option<i32>,
}

impl World {
    pub fn new(q: u16, scrambled: bool, key: u64) -> Self {
        assert!(matches!(q, 1 | 4));
        let mut map = [std::array::from_fn(|i| i as u16); 2];
        if scrambled {
            let mut dice = Dice::new(key);
            for p in &mut map {
                dice.shuffle(p);
            }
        }
        Self {
            q,
            map,
            calls: 0,
            failures: 0,
            spikes: 0,
            hits: 0,
            early: 0,
            start: None,
        }
    }

    pub fn step(
        &mut self,
        State { t, b, g, w }: State,
        arm: usize,
        [weather, demand]: [u16; 2],
    ) -> (State, i32) {
        self.calls += 1;
        let u = arm as i32;
        let h = self.map[0][(weather >> 7) as usize];
        let k = self.map[1][(demand >> 7) as usize];
        let eta = match k {
            0..=127 => -1,
            128..=383 => 0,
            n if n < 512 - self.q => 1,
            _ => 16,
        };
        let (load, price) = tariff(t);
        let x = b + u - load - w - eta;
        self.failures += usize::from(x < 0);
        self.spikes += usize::from(eta == 16);
        self.early += usize::from(*self.start.get_or_insert(t) == t && eta == 16);
        self.hits += usize::from(eta == 16 && x < 0);
        let cost = price * u
            + (u - g).pow(2)
            + 2 * (x - 31).max(0)
            + 256 * i32::from(x < 0)
            + 32 * (-x).max(0);
        let next = State {
            t: (t + 1) % 24,
            b: x.clamp(0, 31),
            g: u,
            w: i32::from(h >= if w == 0 { 448 } else { 128 }),
        };
        (next, cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticket_law_is_invariant() {
        for scrambled in [true, false] {
            for q in [1, 4] {
                for w in 0..2 {
                    let mut world = World::new(q, scrambled, 15);
                    let start = State {
                        t: 6,
                        b: 0,
                        g: 0,
                        w,
                    };
                    let mut counts = [0; 23];
                    let mut next = 0;
                    for i in 0..512 {
                        let (s, cost) = world.step(start, 0, [i << 7, i << 7]);
                        counts[((cost - 256) / 32) as usize] += 1;
                        next += s.w;
                        assert_eq!(s.b, 0);
                    }
                    let base = 5 + w as usize;
                    assert_eq!(
                        (
                            counts[base - 1],
                            counts[base],
                            counts[base + 1],
                            counts[base + 16]
                        ),
                        (128, 256, 128 - q, q)
                    );
                    assert_eq!(next, if w == 0 { 64 } else { 384 });
                }
            }
        }
    }

    #[test]
    fn limits_and_charge() {
        let mut world = World::new(1, false, 0);
        let s = State {
            t: 23,
            b: 31,
            g: 0,
            w: 0,
        };
        assert_eq!(feedback(s), 1);
        assert_eq!(
            feedback(State {
                t: 0,
                b: 13,
                g: 2,
                w: 0
            }),
            2
        );
        let (next, cost) = world.step(s, 7, [0; 2]);
        assert_eq!(
            next,
            State {
                t: 0,
                b: 31,
                g: 7,
                w: 0
            }
        );
        assert_eq!(cost, 28 + 49 + 8);
    }
}
