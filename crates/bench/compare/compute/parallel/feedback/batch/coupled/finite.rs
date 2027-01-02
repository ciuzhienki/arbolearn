//! Exhaustive cross-list moments on small fixed mixtures.
//! Run the binary without arguments. The generator is independent of the library.

const MAX_K: usize = 6;
const GROUPS: usize = 3;
const WIDTH: usize = GROUPS + 2 * MAX_K;

struct Stream(u64);

impl Stream {
    fn pick(&mut self, limit: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 16) % limit
    }
}

#[derive(Debug)]
struct Menu {
    k: usize,
    atoms: usize, // Other classes consist of increasingly many equal labels.
    u: [u64; GROUPS],
    m: [u64; GROUPS],
    x: [u64; GROUPS],
}

#[derive(Clone, Copy, Default)]
struct Event {
    i: usize,
    j: usize,
    same: bool,
    probability: f64,
}

struct Population<'a> {
    menu: &'a Menu,
    events: Vec<Event>,
    contrast: [[f64; GROUPS]; GROUPS],
}

fn compress(values: &mut [f64], b: usize) -> f64 {
    for v in values.iter_mut() {
        *v = v.abs();
    }
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut out = 0.0;
    for j in 0..b {
        let light = values[j..].iter().sum::<f64>();
        let count = (b - j) as f64;
        if light >= count * values[j] || j + 1 == b {
            return out + light * light / count;
        }
        out += values[j] * values[j];
    }
    unreachable!()
}

impl Population<'_> {
    fn moment(&self, samples: &[Event]) -> f64 {
        let mut z = [0.; WIDTH];
        let k = samples.len();
        let atom = |i: usize| self.menu.atoms & (1 << i) != 0;
        for (a, left) in samples.iter().enumerate() {
            let i = left.i;
            let pos = if atom(i) { i } else { GROUPS + 2 * a };
            for (b, right) in samples.iter().enumerate() {
                if a != b {
                    let j = right.j;
                    let neg = if atom(j) {
                        j
                    } else {
                        GROUPS + 2 * b + usize::from(!right.same)
                    };
                    z[pos] += self.contrast[i][j];
                    z[neg] -= self.contrast[i][j];
                }
            }
        }
        let scale = (k * (k - 1)) as f64;
        compress(&mut z[..GROUPS + 2 * k], k / 2 + 1) / (scale * scale)
    }

    // All permutations of repeated event types have the same cost.
    fn visit(
        &self,
        path: &mut [Event; MAX_K],
        offset: usize,
        start: usize,
        run: usize,
        weight: f64,
    ) -> (f64, f64) {
        if offset == self.menu.k {
            return (weight, weight * self.moment(&path[..offset]));
        }
        let (mut sum, mut value) = (0., 0.);
        for j in start..self.events.len() {
            let event = self.events[j];
            let count = if j == start { run + 1 } else { 1 };
            path[offset] = event;
            let (p, x) = self.visit(
                path,
                offset + 1,
                j,
                count,
                weight * event.probability * (offset + 1) as f64 / count as f64,
            );
            sum += p;
            value += x;
        }
        (sum, value)
    }
}

impl Menu {
    fn risk(&self) -> f64 {
        let total = self.u.iter().sum::<u64>() as f64;
        let p = self.u.map(|count| count as f64 / total);
        let t: [_; GROUPS] = std::array::from_fn(|i| self.x[i] as f64 / self.m[i] as f64);
        let sum = |v: [f64; GROUPS]| (0..GROUPS).map(|i| p[i] * v[i]).sum::<f64>();
        let mean = sum(t);
        let high = sum(t.map(|x| x.max(1.0)));
        let mut population = Population {
            menu: self,
            events: Vec::new(),
            contrast: [[0.; GROUPS]; GROUPS],
        };
        let mut norm = 0.0;
        let mut kl = 0.0;
        for i in 0..GROUPS {
            if p[i] == 0.0 {
                continue;
            }
            let d = (t[i] - mean) / mean;
            if self.atoms & (1 << i) != 0 {
                norm += (p[i] * d).powi(2);
            }
            kl += p[i] * ((1.0 + d) * d.ln_1p() - d);
            population.events.push(Event {
                i,
                j: i,
                same: true,
                probability: p[i] * t[i].min(1.0) / high,
            });
            for j in 0..GROUPS {
                if p[j] == 0.0 {
                    continue;
                }
                population.contrast[i][j] = (t[j] - t[i]) / (t[j] + t[i]);
                let prob =
                    p[i] * p[j] * ((1. - t[i]).max(0.) * t[j] / mean + (t[j] - 1.).max(0.)) / high;
                if prob > 0.0 {
                    population.events.push(Event {
                        i,
                        j,
                        same: false,
                        probability: prob,
                    });
                }
            }
        }
        if kl < 1e-13 {
            return f64::NAN;
        }
        let (mass, moment) = population.visit(&mut [Event::default(); MAX_K], 0, 0, 0, 1.);
        assert!((mass - 1.).abs() < 1e-11);
        (moment - norm) * self.k as f64 / (4. * kl)
    }
}

fn main() {
    let mut stream = Stream(419723);
    for k in 2..=MAX_K {
        let (mut maximum, mut failures, mut used) = (0., 0, 0);
        let mut worst = None;
        for index in 0..10_000 {
            let groups = if index % 2 == 0 { 2 } else { 3 };
            let mut u = std::array::from_fn(|_| (stream.pick(100) + 1) << stream.pick(16));
            if groups == 2 {
                u[2] = 0;
            }
            let m: [_; GROUPS] = std::array::from_fn(|_| 1000 + stream.pick(1_000_000));
            let x = std::array::from_fn(|j| match index % 7 {
                0 => m[j] + stream.pick(5),
                1 => m[j] - (stream.pick(500) + 1),
                2 if j == 0 => m[j],
                3 => m[j] * (1 + stream.pick(8)),
                4 => 1 + stream.pick(m[j]),
                _ => 1 + stream.pick(1_000_000),
            });
            let menu = Menu {
                k,
                atoms: stream.pick(1 << groups) as usize,
                u,
                m,
                x,
            };
            let ratio = menu.risk();
            if ratio.is_nan() {
                continue;
            }
            used += 1;
            if ratio > maximum {
                maximum = ratio;
                worst = Some(menu);
            }
            if ratio > 1. + 1e-7 {
                failures += 1;
            }
        }
        println!(
            "k={k} used={used} failures={failures} maximum={maximum:.12} {:?}",
            worst.unwrap()
        );
    }
}
