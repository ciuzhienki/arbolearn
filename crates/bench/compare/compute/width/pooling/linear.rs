//! Follow a continuous scalar state without enumerating any state grid.
use super::*;
use arbolearn::model::{Input, Transition};
const SIGMA: f64 = 0.2;
const END: usize = 6;
type Coeff = [f64; 2];
type Curve = [Coeff; END + 1];

fn fit(rows: &[[f64; 3]]) -> (Coeff, bool) {
    let (mut xx, mut uu, mut xu, mut xy, mut uy) = (0., 0., 0., 0., 0.);
    for &[x, u, y] in rows {
        xx += x * x;
        uu += u * u;
        xu += x * u;
        xy += x * y;
        uy += u * y;
    }
    let trace: f64 = xx + uu;
    let ridge = xx * uu - xu * xu <= 1e-12 * trace * trace;
    if ridge {
        xx += 1e-6 * trace.max(1.);
        uu += 1e-6 * trace.max(1.);
    }
    let det = xx * uu - xu * xu;
    (
        [(uu * xy - xu * uy) / det, (xx * uy - xu * xy) / det],
        ridge,
    )
}

fn dose(t: usize, x: f64, i: usize) -> f64 {
    if t == 0 {
        -1. + 2. * i as f64 / 31.
    } else {
        -0.25 * i as f64 * x
    }
}
fn width(t: usize) -> usize {
    if t == 0 { 32 } else { 8 }
}
fn solve([a, b]: Coeff, short: bool) -> Curve {
    let mut values = [[1., 0.]; END + 1];
    // The terminal state has unit cost. One stage with zero continuation also has unit cost at gain zero.
    for t in ((if short { END - 1 } else { 1 })..END).rev() {
        let [p, c] = values[t + 1];
        let next = (0..8)
            .map(|i| {
                let k = i as f64 * 0.25;
                1. + 0.2 * k * k + GAMMA * p * (a - b * k).powi(2)
            })
            .fold(f64::INFINITY, f64::min);
        values[t] = [next, GAMMA * (c + p * SIGMA * SIGMA)];
    }
    values
}

fn scores([a, b]: Coeff, curve: &Curve, t: usize, x: f64) -> Vec<f64> {
    let [p, c] = curve[t + 1];
    (0..width(t))
        .map(|i| {
            let u = dose(t, x, i);
            -(x * x + 0.2 * u * u + GAMMA * (p * ((a * x + b * u).powi(2) + SIGMA * SIGMA) + c))
        })
        .collect()
}

#[derive(Clone, Copy)]
struct State {
    t: usize,
    x: f64,
    chance: bool,
}

struct Model<'a> {
    fits: &'a [Coeff; 6],
    curves: &'a [Curve; 7],
    name: &'static str,
}

impl Model<'_> {
    fn scores(&self, t: usize, x: f64) -> Vec<f64> {
        average(self.name, |i, j| {
            Ok(scores(self.fits[i], &self.curves[j], t, x))
        })
        .unwrap()
    }
    fn decision(&self, t: usize, x: f64) -> Prediction<State, usize, f64> {
        if t == END {
            return Prediction::Terminal(-x * x);
        }
        let (_, j) = parts(self.name)[0];
        let q = self.scores(t, x);
        let w = tasks::standardize(&q);
        let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let value = if t == 0 {
            match self.name {
                "Short" => -(x * x + 0.2 / 31. / 31.),
                "Mean" => scores(self.fits[j], &self.curves[j], 0, x)
                    .into_iter()
                    .fold(f64::NEG_INFINITY, f64::max),
                _ => q[top(&q)],
            }
        } else {
            let [p, c] = self.curves[j][t];
            -(p * x * x + c)
        };
        Prediction::Decision {
            handle: State {
                t,
                x,
                chance: false,
            },
            player: 0,
            value,
            actions: (0..width(t)).collect(),
            priors: w.iter().map(|v| (v - max).exp() as f32).collect(),
        }
    }
    fn step(&self, s: State, i: usize) -> Transition<State, usize, f64> {
        let State { t, x, chance } = s;
        if chance {
            return Transition {
                reward: 0.,
                discount: 1.,
                child: self.decision(t, x + if i == 0 { -SIGMA } else { SIGMA }),
            };
        }
        let (m, j) = parts(self.name)[0];
        let [a, b] = self.fits[m];
        let u = dose(t, x, i);
        let z = a * x + b * u;
        let [p, c] = self.curves[j][t + 1];
        Transition {
            reward: -(x * x + 0.2 * u * u),
            discount: GAMMA,
            child: Prediction::Chance {
                handle: State {
                    t: t + 1,
                    x: z,
                    chance: true,
                },
                value: -(p * (z * z + SIGMA * SIGMA) + c),
                outcomes: vec![(0, 0.5), (1, 0.5)],
            },
        }
    }
}

impl Evaluator<State, usize, f64> for &Model<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<State, usize>],
        out: &mut Vec<Transition<State, usize, f64>>,
    ) {
        out.extend(batch.iter().map(|i| self.step(i.parent, i.action)));
    }
}

pub fn run(out: &mut impl Write, seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let param = [0.7 + 0.4 * rng.open01(), 0.5 + 0.6 * rng.open01()];
    let xs = [(); POOL].map(|_| 2. * rng.open01() - 1.);
    let mut stream = Rng::new(rng.next_u64());
    let keys = [(); POOL].map(|_| rng.next_u64());
    let mut order = Rng::new(!seed);
    let start = Instant::now();
    let samples = [(); 48].map(|_| {
        let x = 2. * stream.open01() - 1.;
        let u = 2. * stream.open01() - 1.;
        let y = param[0] * x + param[1] * u + (2. * stream.open01() - 1.) * 3_f64.sqrt() * SIGMA;
        [x, u, y]
    });
    writeln!(out, "\t48\t{}", start.elapsed().as_nanos())?;
    let mut fits = [[0.; 2]; 6];
    let mut curves = [[[0.; 2]; END + 1]; 7];
    let mut blocks = [0, 1, 2, 3, 4, 5];
    order.shuffle(&mut blocks);
    for i in blocks {
        let (a, b) = BLOCKS[i];
        let start = Instant::now();
        let (coef, ridge) = fit(&samples[a..b]);
        let fit_ns = start.elapsed().as_nanos();
        fits[i] = coef;
        let start = Instant::now();
        curves[i] = solve(coef, false);
        writeln!(
            out,
            "B\t{i}\t{fit_ns}\t0\t{}\t5\t0\t{}\t{}\t{}",
            start.elapsed().as_nanos(),
            u8::from(ridge),
            coef[0],
            coef[1]
        )?;
    }
    let start = Instant::now();
    curves[SHORT] = solve(fits[P], true);
    writeln!(out, "H\t{}\t1", start.elapsed().as_nanos())?;
    let mut methods = METHODS;
    order.shuffle(&mut methods);
    for name in methods {
        let model = Model {
            fits: &fits,
            curves: &curves,
            name,
        };
        direct(out, name, 0, None, &[0, 1, 2, 3, 4, 5, 6, 7], |s| {
            Ok(model.scores(0, xs[s]))
        })?;
        if !matches!(name, "Pool" | "Short" | "Mean") {
            continue;
        }
        writeln!(out, "G\t{name}\t0\t0\t0")?;
        searches(out, seed, name, |k, b| {
            let start = Instant::now();
            search(&model, model.decision(0, xs[k]), b, keys[k], start)
        })?;
    }
    let optimal = solve(param, false);
    for (s, x) in xs.into_iter().enumerate() {
        write!(out, "R\t{s}\t{}", keys[s])?;
        values(out, &scores(param, &optimal, 0, x))?;
        writeln!(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn singular_and_noiseless() {
        assert!(fit(&[[0., 0., 0.]]).1);
        assert!(fit(&[[1., 1., 3.]; 16]).1);
        assert_eq!(fit(&[[1., 0., 1.], [0., 1., 2.]]), ([1., 2.], false));
    }
    #[test]
    fn first_backup() {
        let fits = [[0.85, 0.67]; 6];
        let mut curves = [solve(fits[0], false); 7];
        curves[6] = solve(fits[0], true);
        for name in ["Pool", "Short", "Mean"] {
            let model = Model {
                fits: &fits,
                curves: &curves,
                name,
            };
            let root = model.decision(0, 0.3);
            for (i, q) in model.scores(0, 0.3).iter().enumerate() {
                let step = model.step(*root.handle().unwrap(), i);
                assert!((q - step.action_value()).abs() < 1e-12);
                let h = *step.child.handle().unwrap();
                let mean =
                    0.5 * (model.step(h, 0).action_value() + model.step(h, 1).action_value());
                assert!((mean - step.child.value()).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn different_dynamics_and_priors() {
        let mut fits = [[0.9, 0.65]; 6];
        fits[1] = [0.7, 0.55];
        fits[2] = [0.95, 0.8];
        let mut curves = [solve(fits[0], false); 7];
        curves[1] = solve(fits[1], false);
        curves[2] = solve(fits[2], false);
        let model = Model {
            fits: &fits,
            curves: &curves,
            name: "Mean",
        };
        let root = model.decision(0, 0.61);
        let ab = scores(fits[0], &curves[1], 0, 0.61);
        let cc = scores(fits[2], &curves[2], 0, 0.61);
        let bb = scores(fits[1], &curves[1], 0, 0.61);
        assert_eq!(root.value(), bb[top(&bb)]);
        assert_ne!(ab, cc);
        for (i, w) in model.scores(0, 0.61).into_iter().enumerate() {
            assert_eq!(w, (ab[i] + cc[i]) * 0.5);
            assert!((model.step(*root.handle().unwrap(), i).action_value() - ab[i]).abs() < 1e-12);
        }
        let short = Model {
            name: "Short",
            ..model
        };
        assert!((short.decision(0, 0.61).value() + 0.61_f64.powi(2) + 0.2 / 961.).abs() < 1e-12);
    }
}
