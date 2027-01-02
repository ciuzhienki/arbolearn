//! Sample logged histories and integrate the payoffs of frozen policies.
//! usage: study FIRST COUNT [blind]

mod game;
mod policy;
#[cfg(test)]
mod tests;

use arbolearn::rng::Rng;
use game::History;
use policy::{Completed, Fit, Past};
use std::{
    array, env,
    io::{self, Write},
};

const SCHEDULES: [(&str, [usize; 8]); 5] = [
    ("stable", [80; 8]),
    ("sudden", [80, 80, 80, 80, 20, 20, 20, 20]),
    ("gradual", [85, 75, 65, 55, 45, 35, 25, 15]),
    ("return", [70, 70, 20, 20, 20, 85, 85, 85]),
    ("noisy", [70, 70, 20, 20, 20, 85, 85, 85]),
];

#[derive(Clone, Copy)]
struct Law {
    x: usize,
    coin: usize,
    cue: usize,
}

fn draw(rng: &mut Rng, p: usize) -> u8 {
    u8::from(rng.index(100).unwrap() < p)
}

impl Law {
    fn log(self, rng: &mut Rng) -> Completed {
        let bit = draw(rng, self.x);
        let g = draw(rng, self.coin);
        let mut h = History::root(bit);
        let mut payments = [0; 4];
        for (i, v) in payments.iter_mut().enumerate() {
            *v = h.points(h.guess(g), bit);
            if i != 3 {
                h = h.next(bit, bit ^ (1 - draw(rng, self.cue)));
            }
        }
        Completed {
            bit,
            cues: h.cues,
            opening: payments[0] as u8,
        }
    }

    fn scores(self, observations: &[Completed; 8], fit: &Fit) -> [f64; 12] {
        let mut result = [0.; 12];
        // Sum over the opponent's private draw once for the entire game.
        for x in 0..2 {
            for g in 0..2 {
                let mass = prob(self.x, x) * prob(self.coin, g);
                let p = prob(self.cue, x);
                let h = History::root(x);
                for r in 0..2 {
                    result[usize::from(2 * x + r)] += mass * go(h, g, r, &fit.later, [p; 3]);
                }
                result[5] += mass * go(h, g, fit.plan[h.index()] / 8, &fit.plan, [p; 3]);
                result[4] += mass * go(h, g, fit.greedy[h.index()] / 8, &fit.greedy, [p; 3]);
            }
        }
        // The validation estimates use only the corresponding completed games.
        for &obs in observations {
            let h = History::root(obs.bit);
            let tape = array::from_fn(|i| f64::from((obs.cues >> (2 - i)) & 1));
            for r in 0..2 {
                result[6 + usize::from(2 * obs.bit + r)] +=
                    go(h, obs.guess(), r, &fit.later, tape) / 8.;
            }
            result[11] += go(h, obs.guess(), fit.plan[h.index()] / 8, &fit.plan, tape) / 8.;
            result[10] += go(h, obs.guess(), fit.greedy[h.index()] / 8, &fit.greedy, tape) / 8.;
        }
        result
    }
}

fn prob(parameter: usize, bit: u8) -> f64 {
    (if bit == 1 { parameter } else { 100 - parameter }) as f64 / 100.
}

fn go(h: History, g: u8, r: u8, votes: &[u8; 170], chance: [f64; 3]) -> f64 {
    let mut sum = f64::from(h.points(h.guess(g), r)) / 32.;
    if h.len < 3 {
        let yes = chance[usize::from(h.len)];
        for (c, p) in [(0, 1. - yes), (1, yes)] {
            if p == 0. {
                continue;
            }
            let next = h.next(r, c);
            let q = f64::from(votes[next.index()]) / 8.;
            if q < 1. {
                sum += p * (1. - q) * go(next, g, 0, votes, chance);
            }
            if q > 0. {
                sum += p * q * go(next, g, 1, votes, chance);
            }
        }
    }
    sum
}

fn digits(xs: &[u8]) -> String {
    xs.iter().map(|x| char::from(b'0' + *x)).collect()
}

fn series(seed: u64, schedule: usize, out: &mut impl Write) -> io::Result<()> {
    let mut events = Rng::new(seed);
    let mut stream = Rng::new(seed ^ 0x2764_c128_1557_91ad);
    let mut past = Past::default();
    let (name, chances) = SCHEDULES[schedule];
    for (batch, x) in chances.into_iter().enumerate() {
        let forecasts = past.allocation();
        let fit = past.fit(&mut stream);
        let law = Law {
            x,
            coin: if seed.is_multiple_of(2) { 75 } else { 25 },
            cue: if schedule == 4 { 65 } else { 75 },
        };
        let observations = array::from_fn(|_| law.log(&mut events));
        let scores = law.scores(&observations, &fit);
        write!(out, "{seed}\t{name}\t{batch}")?;
        for count in past.counts() {
            write!(out, "\t{count}")?;
        }
        for values in [
            forecasts.windows,
            forecasts.decay,
            forecasts.adaptive,
            forecasts.choice,
        ] {
            write!(out, "\t{}", digits(&values))?;
        }
        write!(out, "{}", forecasts.history)?;
        write!(out, "\t{}\t{}", fit.steps, digits(&fit.later[2..]))?;
        for vote in fit.roots.into_iter().flatten() {
            write!(out, "\t{vote}")?;
        }
        write!(out, "\t")?;
        for obs in observations {
            write!(out, "{:02x}", obs.packed())?;
        }
        for value in scores {
            write!(out, "\t{value:.16}")?;
        }
        writeln!(out)?;
        if batch < 7 {
            past.observe(&observations, &forecasts);
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(args.len() == 2 || (args.len() == 3 && args[2] == "blind")) {
        return Err(io::Error::other("usage: study FIRST COUNT [blind]"));
    }
    let first: u64 = args[0].parse().map_err(io::Error::other)?;
    let count: u64 = args[1].parse().map_err(io::Error::other)?;
    let end = first
        .checked_add(count)
        .ok_or_else(|| io::Error::other("seed overflow"))?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for seed in first..end {
        for schedule in 0..if args.len() == 3 { 5 } else { 3 } {
            series(seed, schedule, &mut out)?;
        }
    }
    out.flush()
}
