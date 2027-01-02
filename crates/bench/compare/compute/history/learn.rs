//! A full-batch CPU reference. Predict once per state, reuse the predictions for all three actions, and keep the target cache until the next copy.

use crate::loss::{Loss, Metrics, Moment, PAIRS};
use crate::task::{ACTIONS, GAMMA, Row, Sample, TRAIN, draw, features};
use std::io::{self, Read, Write};

pub const PERIOD: usize = 28;
const INPUTS: usize = 3;
const WIDTH: usize = 32;
const HEAD: usize = (INPUTS + 1) * WIDTH;
const BIAS: usize = HEAD + WIDTH * ACTIONS;
pub const PARAMS: usize = BIAS + ACTIONS;
pub type Model = [f64; PARAMS];

struct Prediction {
    hidden: [f64; WIDTH],
    q: Row,
}

impl Prediction {
    fn new(model: &Model, row: usize) -> Self {
        let mut hidden = [0.; WIDTH];
        hidden.copy_from_slice(&model[INPUTS * WIDTH..HEAD]);
        for (x, layer) in features(row).iter().zip(model.as_chunks::<WIDTH>().0) {
            for (value, w) in hidden.iter_mut().zip(layer) {
                *value += w * x;
            }
        }
        for value in &mut hidden {
            *value = value.max(0.);
        }
        let q = std::array::from_fn(|a| {
            let start = HEAD + a * WIDTH;
            hidden
                .iter()
                .zip(&model[start..start + WIDTH])
                .fold(model[BIAS + a], |value, (h, w)| value + h * w)
        });
        Self { hidden, q }
    }

    fn backward(&self, model: &Model, row: usize, slopes: Row, gradient: &mut Model) {
        let mut back = [0.; WIDTH];
        for (a, slope) in slopes.iter().enumerate() {
            gradient[BIAS + a] += slope;
            let start = HEAD + a * WIDTH;
            for (k, value) in back.iter_mut().enumerate() {
                gradient[start + k] += self.hidden[k] * slope;
                *value += model[start + k] * slope;
            }
        }
        for (value, h) in back.iter_mut().zip(&self.hidden) {
            if *h <= 0. {
                *value = 0.;
            }
        }
        for (x, layer) in features(row)
            .into_iter()
            .chain([1.])
            .zip(gradient.as_chunks_mut::<WIDTH>().0)
        {
            for (w, d) in layer.iter_mut().zip(back) {
                *w += d * x;
            }
        }
    }
}

pub fn scores(model: &Model, row: usize) -> [f32; ACTIONS] {
    Prediction::new(model, row).q.map(|q| q as f32)
}

fn cache(target: &Model) -> [Row; TRAIN] {
    std::array::from_fn(|i| {
        if i % 6 < 2 {
            [0.; ACTIONS]
        } else {
            Prediction::new(target, i).q
        }
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Learner {
    pub step: usize,
    pub online: Model,
    first: Model,
    second: Model,
    target: Model,
    cached: [Row; TRAIN],
    loss: Loss,
    evidence: Vec<Moment>,
}

impl Learner {
    pub fn new(seed: u64, loss: Loss) -> Self {
        let mut online = [0.; PARAMS];
        let scale = (6. / (INPUTS + WIDTH) as f64).sqrt();
        for (i, w) in online.iter_mut().enumerate() {
            if i < INPUTS * WIDTH || (HEAD..BIAS).contains(&i) {
                *w = (2. * draw(seed, i) - 1.) * scale;
            }
        }
        let evidence = if matches!(loss, Loss::Reliable | Loss::Warm) {
            vec![Moment::default(); TRAIN * PAIRS.len()]
        } else {
            Vec::new()
        };
        Self {
            step: 0,
            online,
            first: [0.; PARAMS],
            second: [0.; PARAMS],
            target: online,
            cached: cache(&online),
            loss,
            evidence,
        }
    }

    pub fn advance(&mut self, batch: &[[Sample; ACTIONS]; TRAIN]) -> Metrics {
        let current: [_; TRAIN] = std::array::from_fn(|row| Prediction::new(&self.online, row));
        let mut gradient = [0.; PARAMS];
        let mut total = Metrics::default();
        for (i, samples) in batch.iter().enumerate() {
            let labels = samples.map(|sample| {
                sample.reward
                    + sample.next.map_or(0., |next| {
                        let q = current[next].q;
                        let best = (1..ACTIONS).fold(0, |a, b| if q[b] > q[a] { b } else { a });
                        GAMMA * self.cached[next][best]
                    })
            });
            let pairs = PAIRS.len();
            let evidence = if self.evidence.is_empty() {
                &mut [][..]
            } else {
                &mut self.evidence[i * pairs..(i + 1) * pairs]
            };
            let (metrics, slopes) =
                self.loss
                    .gradient(current[i].q, labels, evidence, self.step % PERIOD);
            current[i].backward(&self.online, i, slopes, &mut gradient);
            total.common += metrics.common;
            total.objective += metrics.objective;
            total.rank_scale += metrics.rank_scale;
        }
        let batch_size = (TRAIN * ACTIONS) as f64;
        self.step += 1;
        let mean_scale = 1. - 0.9_f64.powi(self.step as i32);
        let variance_scale = 1. - 0.999_f64.powi(self.step as i32);
        for (i, sum) in gradient.iter().enumerate() {
            let g = sum / batch_size;
            self.first[i] = 0.9 * self.first[i] + 0.1 * g;
            self.second[i] = 0.999 * self.second[i] + 0.001 * g * g;
            let estimate = self.first[i] / mean_scale;
            let deviation = (self.second[i] / variance_scale).sqrt();
            self.online[i] -= 0.004 * estimate / (deviation + 1e-8);
        }
        if self.step.is_multiple_of(PERIOD) {
            self.target = self.online;
            self.cached = cache(&self.target);
            self.evidence.fill(Moment::default());
        }
        Metrics {
            common: total.common / batch_size,
            objective: total.objective / batch_size,
            rank_scale: total.rank_scale / (TRAIN * PAIRS.len()) as f64,
        }
    }

    // The experiment binds replay, loss, and initialization separately. Only the target cache can be recomputed.
    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&(self.step as u64).to_le_bytes())?;
        for model in [&self.online, &self.first, &self.second, &self.target] {
            for value in model {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        for pair in &self.evidence {
            out.write_all(&pair.mean.to_le_bytes())?;
            out.write_all(&pair.m2.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn restore(&mut self, input: &mut impl Read) -> io::Result<()> {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        self.step = u64::from_le_bytes(bytes) as usize;
        let mut value = || -> io::Result<f64> {
            input.read_exact(&mut bytes)?;
            Ok(f64::from_le_bytes(bytes))
        };
        for model in [
            &mut self.online,
            &mut self.first,
            &mut self.second,
            &mut self.target,
        ] {
            for x in model {
                *x = value()?;
            }
        }
        for pair in &mut self.evidence {
            pair.mean = value()?;
            pair.m2 = value()?;
        }
        self.cached = cache(&self.target);
        Ok(())
    }
}
