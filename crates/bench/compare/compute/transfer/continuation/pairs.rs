//! Evaluate both opening reports against a shared private guess and public cues.

use super::{Counts, history};
use crate::game::History;
use arbolearn::rng::Rng;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Differences {
    pub immediate: i16,
    pub random: i16,
    pub aligned: i16,
    pub fixed: i16,
    pub wide: i16,
}

#[derive(Clone, Copy, Default)]
pub struct World {
    guess: u8,
    cues: [u8; 3],
    reports: [u8; 3],
}

impl World {
    pub fn draw(h: History, fit: Counts, rng: &mut Rng) -> Self {
        let mut tape = World {
            guess: u8::from(rng.index(2 + fit.n).unwrap() <= fit.ones),
            ..Self::default()
        };
        for i in usize::from(h.len)..3 {
            tape.cues[i] = h.bit ^ u8::from(rng.index(2 + 3 * fit.n).unwrap() > fit.correct);
            tape.reports[i] = rng.index(2).unwrap() as u8;
        }
        tape
    }
    fn play(self, h: History, first: u8, later: Option<&[u8; 170]>, steps: &mut u32) -> (i16, i16) {
        let mut key = h;
        let mut r = first;
        let initial = h.points(h.guess(self.guess), first) as i16;
        *steps += 1;
        let mut sum = initial;
        while key.len < 3 {
            let j = usize::from(key.len);
            key = key.next(r, self.cues[j]);
            r = match later {
                Some(table) => {
                    let choice = table[key.index()];
                    assert!(choice <= 1);
                    choice
                }
                None => self.reports[j],
            };
            sum += key.points(key.guess(self.guess), r) as i16;
            *steps += 2;
        }
        (initial, sum)
    }
}

pub fn solve(
    fit: Counts,
    rng: &mut Rng,
    wide: &mut Rng,
    greedy: &[u8; 170],
    counts: &mut [u32; 6],
) -> [[Differences; 170]; 2] {
    let mut deployed = [[2; 170]; 2];
    let mut result = [[Differences::default(); 170]; 2];
    for k in (0..170).rev() {
        let key = history(k);
        let limits = if k < 2 { [32, 32] } else { [4, 8] };
        for i in 0..limits[1] {
            let world = World::draw(key, fit, rng);
            let [a, b] = [0, 1].map(|r| world.play(key, r, None, &mut counts[1]));
            let [f, g] = [0, 1].map(|r| world.play(key, r, Some(greedy), &mut counts[4]));
            for (level, limit) in limits.into_iter().enumerate() {
                if i < limit {
                    let [x, y] = [0, 1].map(|r| {
                        world.play(key, r, Some(&deployed[level]), &mut counts[level + 2])
                    });
                    assert_eq!(a.0, x.0);
                    assert_eq!(b.0, y.0);
                    let d = &mut result[level][k];
                    d.immediate += b.0 - a.0;
                    d.wide += b.0 - a.0;
                    d.fixed += g.1 - f.1;
                    d.random += b.1 - a.1;
                    d.aligned += y.1 - x.1;
                }
            }
        }
        let extra = limits.map(|n| n * usize::from(6 - 2 * key.len));
        for i in 0..extra[1] {
            let secret = u8::from(wide.index(2 + fit.n).unwrap() <= fit.ones);
            let g = key.guess(secret);
            let delta = (key.points(g, 1) - key.points(g, 0)) as i16;
            counts[5] += 2;
            for (level, n) in extra.into_iter().enumerate() {
                if i < n {
                    result[level][k].wide += delta;
                }
            }
        }
        for level in 0..2 {
            deployed[level][k] = u8::from(result[level][k].aligned > 0);
        }
    }
    result
}
