//! Match the sampled objectives in the decision study. The label differences are detached from the prediction gradient.

use crate::task::Row;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Loss {
    Huber,
    Centered,
    Ranking(f64),
    Reliable,
    Warm,
}

pub const LOSSES: [Loss; 7] = [
    Loss::Huber,
    Loss::Centered,
    Loss::Ranking(0.25),
    Loss::Ranking(0.5),
    Loss::Ranking(1.),
    Loss::Reliable,
    Loss::Warm,
];

pub const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moment {
    pub mean: f64,
    pub m2: f64,
}

impl Moment {
    fn weight(&self, count: usize) -> f64 {
        if count < 2 || self.mean == 0. {
            return 0.;
        }
        let squared = self.mean * self.mean;
        squared / (squared + self.m2 / (count - 1) as f64)
    }

    fn add(&mut self, gap: f64, count: usize) {
        let delta = gap - self.mean;
        self.mean += delta / (count + 1) as f64;
        self.m2 += delta * (gap - self.mean);
    }
}

fn huber(error: f64) -> (f64, f64) {
    let slope = error.clamp(-1., 1.);
    (slope * (error - 0.5 * slope), slope)
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    pub common: f64,
    pub objective: f64,
    pub rank_scale: f64,
}

impl Loss {
    pub fn gradient(self, q: Row, y: Row, evidence: &mut [Moment], age: usize) -> (Metrics, Row) {
        let e: Row = std::array::from_fn(|i| q[i] - y[i]);
        let mut metrics = Metrics::default();
        let mut slopes = e.map(|error| {
            let (loss, slope) = huber(error);
            metrics.common += loss;
            slope
        });
        metrics.objective = metrics.common;
        match self {
            Self::Huber => (),
            Self::Centered => {
                let mean = e.iter().sum::<f64>() / 3.;
                let centered = e.map(|error| huber(error - mean));
                let offset = centered.iter().map(|(_, slope)| slope).sum::<f64>() / 3.;
                metrics.objective *= 0.25;
                for (slope, (value, derivative)) in slopes.iter_mut().zip(centered) {
                    metrics.objective += 0.75 * value;
                    *slope = 0.25 * *slope + 0.75 * (derivative - offset);
                }
            }
            Self::Ranking(_) | Self::Reliable | Self::Warm => {
                for (k, (i, j)) in PAIRS.iter().copied().enumerate() {
                    let gap = y[i] - y[j];
                    let scale = if let Self::Ranking(alpha) = self {
                        alpha
                    } else {
                        let weight = if self == Self::Warm && age < 2 {
                            1.
                        } else {
                            evidence[k].weight(age)
                        };
                        evidence[k].add(gap, age);
                        weight
                    };
                    metrics.rank_scale += scale;
                    let violation = gap.abs().min(1.) - gap.signum() * (q[i] - q[j]);
                    if gap != 0. && violation > 0. {
                        let (value, slope) = huber(violation);
                        metrics.objective += scale * 0.5 * value;
                        let delta = gap.signum() * scale * 0.5 * slope;
                        slopes[i] -= delta;
                        slopes[j] += delta;
                    }
                }
            }
        }
        (metrics, slopes)
    }
}
