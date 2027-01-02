//! No access to the stopping dates or the replay.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Triangle,
    Copy,
    Mean,
}

pub const KINDS: [Kind; 3] = [Kind::Triangle, Kind::Copy, Kind::Mean];

#[derive(Clone, Debug, PartialEq)]
pub struct Running {
    kind: Kind,
    updates: usize,
    model: Vec<f32>,
}

impl Running {
    pub fn new(kind: Kind, initial: &[f32]) -> Self {
        Self {
            kind,
            updates: 0,
            model: initial.to_vec(),
        }
    }

    pub fn due(&self, step: usize) -> bool {
        self.kind != Kind::Copy || step.is_multiple_of(14)
    }

    pub fn push(&mut self, weights: &[f32]) {
        assert_eq!(self.model.len(), weights.len());
        self.updates += 1;
        let k = self.updates as f32;
        let fraction = if self.kind == Kind::Mean {
            1. / (k + 1.)
        } else {
            2. / (k + 2.)
        };
        for (m, x) in self.model.iter_mut().zip(weights) {
            *m += fraction * (x - *m);
        }
    }

    pub fn at(&self, step: usize) -> &[f32] {
        let n = if self.kind == Kind::Copy {
            step / 14
        } else {
            step
        };
        assert_eq!(self.updates, n);
        &self.model
    }
}

/// The fixed comparators know the stop in advance. Match their mean date to 2T/3.
pub fn dates(end: usize) -> [usize; 9] {
    let numerators: [usize; 9] = std::array::from_fn(|j| end * (4 + j));
    let mut dates = numerators.map(|x| x / 12);
    let mut order: [usize; 9] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(numerators[i] % 12), i));
    let missing = 6 * end - dates.iter().sum::<usize>();
    for &i in &order[..missing] {
        dates[i] += 1;
    }
    dates
}

#[test]
fn linear_path() {
    for kind in KINDS {
        let mut avg = Running::new(kind, &[0., -1.]);
        for t in 1usize..=672 {
            if avg.due(t) {
                avg.push(&[t as f32, -1.]);
            }
            let expected = match kind {
                Kind::Triangle => 2. * t as f32 / 3.,
                Kind::Copy => 2. * (t / 14 * 14) as f32 / 3.,
                Kind::Mean => t as f32 / 2.,
            };
            assert!((avg.at(t)[0] - expected).abs() < 0.002);
            assert_eq!(avg.at(t)[1], -1.);
            if t >= 252 {
                let schedule = dates(t);
                assert_eq!(schedule.iter().sum::<usize>(), 6 * t);
                assert_eq!(schedule[8], t);
                assert!(schedule.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }
    }
}

/// Higher precision arithmetic on the identical input stream, solely for audit.
#[derive(Clone)]
pub struct Audit {
    n: usize,
    values: Vec<f64>,
}

impl Audit {
    pub fn new(initial: &[f32]) -> Self {
        Self {
            n: 0,
            values: initial.iter().map(|&x| f64::from(x)).collect(),
        }
    }

    pub fn push(&mut self, weights: &[f32]) {
        self.n += 1;
        let alpha = 2. / (self.n + 2) as f64;
        assert_eq!(self.values.len(), weights.len());
        for (m, x) in self.values.iter_mut().zip(weights) {
            *m += alpha * (f64::from(*x) - *m);
        }
    }

    pub fn at(&self, step: usize) -> Vec<f32> {
        assert_eq!(self.n, step);
        self.values.iter().map(|&x| x as f32).collect()
    }
}
