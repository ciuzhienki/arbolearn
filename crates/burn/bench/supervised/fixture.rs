//! Identical dense training and validation rows for fresh and resumed learners.
use super::{Objective, Result};
use arbolearn::rng::Rng;
use serde::{Deserialize, Serialize};

pub(super) type Row = (Vec<f32>, Vec<f32>);

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    pub(super) objective: String,
    pub(super) seed: u64,
    pub(super) shape: [usize; 4],
    pub(super) rate: f64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) group: bool,
}

impl Spec {
    fn classes(&self) -> usize {
        match self.objective.as_str() {
            "mse" => 0,
            "joint" => self.shape[3].div_ceil(2),
            _ => self.shape[3],
        }
    }

    pub(super) fn heads(&self) -> Result<Vec<(usize, Objective)>> {
        let outputs = self.shape[3];
        let k = self.classes();
        match self.objective.as_str() {
            "mse" => Ok(vec![(outputs, Objective::MeanSquaredError)]),
            "ce" | "soft" => Ok(vec![(k, Objective::CrossEntropy)]),
            "joint" if k >= 2 && k < outputs => Ok(vec![
                (k, Objective::CrossEntropy),
                (outputs - k, Objective::MeanSquaredError),
            ]),
            _ => Err("invalid objective or output width".into()),
        }
    }
}

pub(super) fn rows(spec: &Spec, seed: u64, count: usize) -> Vec<Row> {
    let [_, d, _, c] = spec.shape;
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| {
            let x: Vec<_> = (0..d).map(|_| (2. * rng.open01() - 1.) as f32).collect();
            let (a, bcd) = x.split_at(c);
            let (b, cd) = bcd.split_at(c);
            let (u, v) = cd.split_at(c);
            let mut y: Vec<_> = a
                .iter()
                .zip(b)
                .zip(u)
                .zip(v)
                .map(|(((&a, &b), &u), &v)| a + 0.75 * b * u + 0.5 * (v.abs() - 0.5))
                .collect();
            if spec.classes() > 0 {
                // Leave regression targets in their original units. A large regression value must never compete for a class label.
                let (classes, _) = y.split_at_mut(spec.classes());
                let k = classes
                    .iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |best, (i, &z)| {
                        if z > best.1 { (i, z) } else { best }
                    })
                    .0;
                let smooth = spec.objective != "ce";
                for (j, t) in classes.iter_mut().enumerate() {
                    *t = if j == k {
                        7.
                    } else if smooth {
                        1.
                    } else {
                        0.
                    };
                }
            }
            (x, y)
        })
        .collect()
}
