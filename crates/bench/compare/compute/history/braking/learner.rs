//! Keep online parameters, optimizer moments, and feedback separate from optional reads.

use super::replay::{B, H, Input};
use super::*;

const TAU: f32 = 2. / 51.;

fn move_toward(dest: &mut [f32], source: &[f32], fraction: f32) {
    for (x, &z) in dest.iter_mut().zip(source) {
        *x += (z - *x) * fraction;
    }
}

fn average(dest: &mut [f32], source: &[f32], age: usize, exp: bool) {
    if age == 1 {
        dest.copy_from_slice(source);
    } else {
        move_toward(dest, source, if exp { TAU } else { 1. / age as f32 });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    Y,
    Sgd,
    Momentum,
    H1,
    H50,
    H100,
    Soft,
}

use Method::*;

impl Method {
    fn rate(self, i: usize) -> f64 {
        match self {
            Y | Sgd | Momentum => [0.01, 0.03, 0.1, 0.3][i],
            _ => [0.001, 0.002, 0.004, 0.008][i],
        }
    }

    fn delayed(self) -> bool {
        matches!(self, H50 | H100 | Soft)
    }
}

#[derive(Clone)]
enum Fast {
    Plain(Vec<f32>),
    Adam(State),
}

#[derive(Clone)]
struct Controller {
    method: Method,
    rate: f64,
    online: Fast,
    // Y carries x. Momentum carries m. Double carries a target.
    auxiliary: Vec<f32>,
    step: usize,
    age: usize,
}

struct Scratch {
    query: Vec<f32>,
    grad: Vec<f32>,
    work: Work,
}

impl Scratch {
    fn new(params: usize) -> Result<Self> {
        Ok(Self {
            query: vec![0.; params],
            grad: vec![0.; params],
            work: Work::new(SHAPE, B)?,
        })
    }
}

impl Controller {
    fn new(method: Method, index: usize, z: &[f32]) -> Self {
        let online = match method {
            Y | Momentum | Sgd => Fast::Plain(z.to_vec()),
            _ => Fast::Adam(State::new(z.to_vec())),
        };
        let auxiliary = match method {
            Momentum => vec![0.; z.len()],
            Sgd | H1 => Vec::new(),
            _ => z.to_vec(),
        };
        Self {
            method,
            rate: method.rate(index),
            online,
            auxiliary,
            step: 0,
            age: 0,
        }
    }

    fn z(&self) -> &[f32] {
        match &self.online {
            Fast::Adam(state) => &state.weights,
            Fast::Plain(z) => z,
        }
    }

    fn reset(&mut self) {
        self.age = 0;
        if self.method == Y
            && let Fast::Plain(z) = &self.online
        {
            self.auxiliary.copy_from_slice(z);
        }
    }

    fn query<'a>(&'a self, buf: &'a mut [f32]) -> &'a [f32] {
        if self.method != Y {
            return self.z();
        }
        for ((dest, &x), &z) in buf.iter_mut().zip(&self.auxiliary).zip(self.z()) {
            *dest = 0.9 * x + 0.1 * z;
        }
        buf
    }

    fn advance(&mut self, batch: &Replay, s: &mut Scratch) -> std::result::Result<f32, Error> {
        let y = self.query(&mut s.query);
        s.work.targets.clone_from(&batch.base);
        if let Some(links) = &batch.successors {
            if self.method.delayed() {
                s.work.backup(&links.roots, Some(y), &self.auxiliary)?;
            } else {
                s.work.backup(&links.roots, None, y)?;
            }
        }
        let loss = s.work.gradient(batch, y, &mut s.grad)?;
        self.step += 1;
        self.age += 1;
        match &mut self.online {
            Fast::Adam(online) => {
                let step = online.advance(&s.grad, self.rate)?;
                debug_assert_eq!(step, self.step);
                match self.method {
                    Soft => move_toward(&mut self.auxiliary, &online.weights, TAU),
                    H50 if step.is_multiple_of(50) => {
                        self.auxiliary.copy_from_slice(&online.weights)
                    }
                    H100 if step.is_multiple_of(100) => {
                        self.auxiliary.copy_from_slice(&online.weights)
                    }
                    _ => {}
                }
            }
            Fast::Plain(z) => {
                if self.method == Momentum {
                    for (m, g) in self.auxiliary.iter_mut().zip(&mut s.grad) {
                        *m = 0.9 * *m + 0.1 * *g;
                        *g = *m;
                    }
                }
                for (param, g) in z.iter_mut().zip(&s.grad) {
                    *param -= self.rate as f32 * *g;
                }
                if self.method == Y {
                    average(&mut self.auxiliary, z, self.age, false);
                }
                if !z.iter().chain(&self.auxiliary).all(|v| v.is_finite()) {
                    return Err(Error::NonFiniteLoss);
                }
            }
        }
        Ok(loss)
    }
}

struct Reads {
    mask: String,
    mean: Vec<f32>,
    ema: Vec<f32>,
    mean_ns: u128,
    ema_ns: u128,
}

impl Reads {
    fn new(c: &Controller, mask: &str) -> Self {
        let mut reads = Self {
            mask: mask.to_owned(),
            mean: Vec::new(),
            ema: Vec::new(),
            mean_ns: 0,
            ema_ns: 0,
        };
        if mask.contains('M') && c.method != Y {
            let now = Instant::now();
            reads.mean = c.z().to_vec();
            reads.mean_ns += now.elapsed().as_nanos();
        }
        if mask.contains('E') {
            let now = Instant::now();
            reads.ema = c.z().to_vec();
            reads.ema_ns += now.elapsed().as_nanos();
        }
        reads
    }

    fn update(&mut self, c: &Controller) {
        for (x, ns, exp) in [
            (&mut self.mean, &mut self.mean_ns, false),
            (&mut self.ema, &mut self.ema_ns, true),
        ] {
            if !x.is_empty() {
                let now = Instant::now();
                average(x, c.z(), c.age, exp);
                *ns += now.elapsed().as_nanos();
            }
        }
    }

    fn get<'a>(&'a self, c: &'a Controller, name: char) -> &'a [f32] {
        match name {
            'L' => c.z(),
            'M' if c.method == Y => &c.auxiliary,
            'M' => &self.mean,
            _ => &self.ema,
        }
    }
}

pub(super) fn trial(input: &Input, key: &str) -> Result<()> {
    let [label, index, mask] = key.split(':').collect::<Vec<_>>()[..] else {
        return Err("bad arm".into());
    };
    let method = match label {
        "Y" => Y,
        "SGD" => Sgd,
        "Momentum" => Momentum,
        "H1" => H1,
        "H50" => H50,
        "H100" => H100,
        "Soft" => Soft,
        _ => return Err("unknown arm".into()),
    };
    let i = index.parse::<usize>()?;
    if i >= 4 || mask.is_empty() || !mask.chars().all(|k| "LME".contains(k)) {
        return Err("invalid configuration".into());
    }
    let now = Instant::now();
    let mut ctl = Controller::new(method, i, &input.initial);
    let mut scratch = Scratch::new(input.initial.len())?;
    let mut core = now.elapsed().as_nanos();
    let mut reads = Reads::new(&ctl, mask);
    let mut changed = None;
    let mut loss_sum = 0.;
    let mut snapshots = Vec::new();
    let mut fork = 0;
    for (tag, batches) in [
        ("early", &input.original.batches[..input.early]),
        ("fork", &input.original.batches[input.early..H]),
        ("late", &input.original.batches[H..]),
        ("shift", &input.priced.batches[..]),
    ] {
        if tag == "shift" {
            let now = Instant::now();
            ctl = changed.take().ok_or("missing fork")?;
            ctl.reset();
            core += now.elapsed().as_nanos();
            // Both optional reads overwrite their old contents on the first post-change step.
        }
        for batch in batches {
            let now = Instant::now();
            let loss = ctl.advance(batch, &mut scratch)?;
            core += now.elapsed().as_nanos();
            loss_sum += f64::from(loss);
            reads.update(&ctl);
        }
        if tag == "fork" {
            let now = Instant::now();
            changed = Some(ctl.clone());
            fork = now.elapsed().as_nanos();
        } else {
            for name in reads.mask.chars() {
                snapshots.push((tag, name, reads.get(&ctl, name).to_vec()));
            }
        }
    }
    let scored = snapshots
        .into_iter()
        .map(|(tag, name, w)| score(&input.starts, tag, name, &w))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "fit\t{key}\t{core}\t{}\t{}\t{fork}\t{loss_sum}",
        reads.mean_ns, reads.ema_ns
    );
    for line in scored {
        println!("{line}");
    }
    Ok(())
}

#[path = "checks.rs"]
mod checks;
pub(super) fn check() -> Result<()> {
    checks::verify()
}
