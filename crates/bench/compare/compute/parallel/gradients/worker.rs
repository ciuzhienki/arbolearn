//! One fixed menu. The Python driver supplies draws from the original integer
//! sampler. Only the measurement code sees the full vector of scores.
use std::io::{self, Read};

const K: usize = 4;
const STEPS: [f64; 4] = [0.0625, 0.25, 1.0, 2.0];
const METHODS: [&str; 5] = ["winner", "ticket", "fill", "ordered", "signed"];
const SCALE: f64 = 1_000_000_000.0;

struct Answer {
    x: f64,
    q: f64,
    f: f64,
}

struct Target {
    y: Vec<f64>,
    v: f64,
}

impl Target {
    fn new(n: usize) -> Self {
        Self {
            y: vec![0.; n],
            v: 0.,
        }
    }

    fn add(&mut self, i: usize, value: f64, score: f64) {
        self.y[i] += value;
        self.v += value * score;
    }
}

struct Observed<'a> {
    i: usize,
    answer: &'a Answer,
    mask: u8,
}

type Lists = [Vec<usize>; K];

// Only observed labels have scores in this view. A list contains positions
// in the paid union, including every repeat and the final ticket.
struct Packet<'a> {
    paid: Vec<Observed<'a>>,
    rows: Lists,
    winners: [usize; K],
}

fn coefficients(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    assert_ne!(n, 0);
    if f.iter().all(|x| *x == f[0]) {
        let sum = f.iter().fold(0., |s, x| 1. + s * x);
        return vec![sum / n as f64; n];
    }
    // Triangular table of means of subset products. Store only nonempty rows.
    let mut means = vec![1.; n * (n + 1) / 2];
    for t in 1..n {
        let start = t * (t + 1) / 2;
        let prev = start - t;
        for k in 1..=t {
            let old = if k == t { 0. } else { means[prev + k] };
            let added = f[t - 1] * means[prev + k - 1];
            means[start + k] = ((t - k) as f64 * old + k as f64 * added) / t as f64;
        }
    }
    let mut adj: Vec<_> = (0..=n).map(|k| 1. / k.max(1) as f64).collect();
    let mut weights = vec![0.; n];
    for t in (1..=n).rev() {
        let prev = (t - 1) * t / 2;
        let mut acc = 0.;
        for k in 1..=t {
            let d = (k as f64 / t as f64) * adj[k];
            acc += d * means[prev + k - 1];
            adj[k - 1] = (t - k + 1) as f64 / t as f64 * adj[k - 1] + d * f[t - 1];
        }
        weights[t - 1] = acc;
    }
    weights
}

struct Pilot {
    // Unweighted means of the two unnormalized moments on distinct pilot labels.
    c: f64,
    cq: f64,
    mass: f64,
    reward: f64,
    held: u8,
}

impl Pilot {
    fn new(p: &[f64], paid: &[Observed], held: u8) -> Self {
        let (mut c, mut cq, mut n) = (0., 0., 0.);
        let (mut mass, mut reward, mut missing) = (0., 0., 1.);
        for &Observed { i, answer: a, mask } in paid {
            if mask != held {
                c += a.x;
                cq += a.x * a.q;
                n += 1.;
                mass += p[i] * a.x;
                reward += p[i] * a.x * a.q;
                missing -= p[i];
            }
        }
        assert!(n > 0.);
        c /= n;
        cq /= n;
        Self {
            c,
            cq,
            mass: mass + missing * c,
            reward: reward + missing * cq,
            held,
        }
    }

    fn base(&self, p: &[f64], paid: &[Observed], out: &mut Target, scale: f64) -> f64 {
        let factor = scale / self.mass;
        out.v += factor * self.reward;
        for obs in paid.iter().filter(|o| o.mask != self.held) {
            out.y[obs.i] += factor * p[obs.i] * (obs.answer.x - self.c);
        }
        factor * self.c
    }
}

fn estimate(p: &[f64], packet: &Packet) -> [Target; METHODS.len()] {
    let [mut draws, mut ticket, mut fill, mut ordered, mut signed] =
        std::array::from_fn(|_| Target::new(p.len()));
    let Packet {
        paid,
        rows,
        winners,
    } = packet;
    let pilot = Pilot::new(p, paid, 0);
    let common = pilot.base(p, paid, &mut fill, 1.);
    let (mut ordered_pad, mut signed_pad) = (0., 0.);
    let one = 1. / K as f64;
    for (h, row) in rows.iter().enumerate() {
        let obs = &paid[winners[h]];
        draws.add(obs.i, one, obs.answer.q);
        let held = 1 << h;
        let pilot = Pilot::new(p, paid, held);
        let f: Vec<_> = row.iter().map(|&j| paid[j].answer.f).collect();
        let weights = coefficients(&f);
        let (mut original, mut integrated) = (one, one);
        let mut reach = one;
        for (t, &j) in row.iter().enumerate() {
            let Observed { i, answer: a, mask } = paid[j];
            let next = if t + 1 == row.len() { 0. } else { reach * a.f };
            ticket.add(i, reach - next, a.q);
            if mask == held {
                let delta = a.x - pilot.c;
                let payoff = a.x * a.q - pilot.cq;
                original -= reach * delta;
                ordered.y[i] += reach * delta;
                ordered.v += reach * payoff;
                let w = one * weights[t];
                integrated -= w * delta;
                signed.y[i] += w * delta;
                signed.v += w * payoff;
            }
            reach = next;
        }
        ordered_pad += pilot.base(p, paid, &mut ordered, original);
        signed_pad += pilot.base(p, paid, &mut signed, integrated);
    }
    for (i, z) in p.iter().enumerate() {
        fill.y[i] += z * common;
        ordered.y[i] += z * ordered_pad;
        signed.y[i] += z * signed_pad;
    }
    [draws, ticket, fill, ordered, signed]
}

#[derive(Default)]
struct Stats {
    policy: f64,
    backup: f64,
    worst_policy: f64,
    worst_backup: f64,
    min_y: f64,
    min_v: f64,
    max_v: f64,
    negative: usize,
    outside: usize,
    gain: [f64; STEPS.len()],
}

impl Stats {
    fn observe(&mut self, prior: &[f64], y: &Target, truth: &Target) {
        let mut mass = 0.;
        let mut err = 0.;
        let mut low: f64 = 1.;
        let mut linear = 0.;
        let mut normalizer = [0.; STEPS.len()];
        for (i, &p) in prior.iter().enumerate() {
            let a = y.y[i];
            let b = truth.y[i];
            let d = a - p;
            mass += a;
            err += (a - b).powi(2);
            linear += b * d;
            low = low.min(a);
            for (sum, step) in normalizer.iter_mut().zip(STEPS) {
                *sum += p * (step * d).exp_m1();
            }
        }
        assert!((mass - 1.).abs() < 1e-11 && y.v.is_finite());
        for ((gain, z), step) in self.gain.iter_mut().zip(normalizer).zip(STEPS) {
            *gain += step * linear - z.ln_1p();
        }
        let val = (y.v - truth.v).powi(2);
        self.policy += err;
        self.backup += val;
        self.worst_policy = self.worst_policy.max(err);
        self.worst_backup = self.worst_backup.max(val);
        self.min_y = self.min_y.min(low);
        self.min_v = self.min_v.min(y.v);
        self.max_v = self.max_v.max(y.v);
        self.negative += usize::from(low < -1e-12);
        self.outside += usize::from(y.v.abs() > 1. + 1e-12);
    }

    fn write(&self, method: &str) {
        print!(
            "{method} {} {} {} {} {} {} {} {} {}",
            self.policy,
            self.backup,
            self.worst_policy,
            self.worst_backup,
            self.min_y,
            self.min_v,
            self.max_v,
            self.negative,
            self.outside
        );
        for gain in self.gain {
            assert!(gain.is_finite());
            print!(" {gain}");
        }
        println!();
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (head, tail) = bytes.split_at(N);
    *bytes = tail;
    head.try_into().unwrap()
}

fn u32le(buf: &mut &[u8]) -> u32 {
    u32::from_le_bytes(take(buf))
}

fn packet<'a>(buf: &mut &[u8], dense: &'a [Answer]) -> Packet<'a> {
    let mut paid = Vec::<Observed>::new();
    let mut slots = vec![usize::MAX; dense.len()];
    let mut rows: Lists = Default::default();
    for (h, row) in rows.iter_mut().enumerate() {
        let n = u32le(buf);
        assert!(n > 0);
        for _ in 0..n {
            let i = usize::from(u16::from_le_bytes(take(buf)));
            if slots[i] == usize::MAX {
                slots[i] = paid.len();
                paid.push(Observed {
                    i,
                    answer: &dense[i],
                    mask: 0,
                });
            }
            paid[slots[i]].mask |= 1 << h;
            row.push(slots[i]);
        }
    }
    let winners = std::array::from_fn(|h| {
        let i = usize::from(u16::from_le_bytes(take(buf)));
        let j = slots[i];
        assert!(rows[h].contains(&j));
        j
    });
    Packet {
        rows,
        paid,
        winners,
    }
}

fn main() {
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw).unwrap();
    let buf = &mut raw.as_slice();
    let n = u32le(buf) as usize;
    let low = u32le(buf);
    let high = u32le(buf);
    assert!(n > 0 && n <= 362 && low > 0 && high > low);
    let mut p = Vec::new();
    let mut dense = Vec::new();
    for _ in 0..n {
        let weight = u64::from_le_bytes(take(buf));
        let q = i32::from_le_bytes(take(buf)) as f64 / SCALE;
        let m = u32le(buf);
        assert!(weight > 0 && (low..=high).contains(&m) && q.abs() <= 1.);
        p.push(weight as f64);
        dense.push(Answer {
            x: m as f64 / high as f64,
            q,
            f: (high - m) as f64 / (high - low) as f64,
        });
    }
    let sum = p.iter().sum::<f64>();
    p.iter_mut().for_each(|a| *a /= sum);
    let z: f64 = p.iter().zip(&dense).map(|(w, a)| w * a.x).sum();
    let mut truth = Target::new(n);
    for (i, a) in dense.iter().enumerate() {
        truth.add(i, p[i] * a.x / z, a.q);
    }
    let blocks = u32le(buf);
    let width = u32le(buf);
    assert!(blocks > 0 && width > 0);
    for block in 0..blocks {
        let mut stats: [Stats; METHODS.len()] = std::array::from_fn(|_| Stats {
            min_y: f64::INFINITY,
            min_v: f64::INFINITY,
            max_v: f64::NEG_INFINITY,
            ..Stats::default()
        });
        let (mut queries, mut tickets, mut longest, mut overflow) = (0, 0, 0, 0);
        for sample in 0..width {
            let input = packet(buf, &dense);
            let length = input.rows.iter().map(Vec::len).max().unwrap();
            queries += input.paid.len();
            tickets += input.rows.iter().map(Vec::len).sum::<usize>();
            longest = longest.max(length);
            overflow += usize::from(length > 64);
            let outputs = estimate(&p, &input);
            for (j, output) in outputs.iter().enumerate() {
                if block == 0 && sample == 0 {
                    print!("{} {}", METHODS[j], output.v);
                    for y in &output.y {
                        print!(" {y}");
                    }
                    println!();
                }
                stats[j].observe(&p, output, &truth);
            }
        }
        println!("block {block} {queries} {tickets} {longest} {overflow}");
        for (st, name) in stats.iter().zip(METHODS) {
            st.write(name);
        }
    }
    assert!(buf.is_empty());
}
