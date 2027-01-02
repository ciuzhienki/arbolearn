//! Charge each teacher lookup and count student passes at the call sites.
use super::model::{Adam, Ridge as Fit, Weights, input};
use super::signal::{Scores, adjusted, distribution};
use super::{Job, K, Menu, Method::*, Model, bounds, streams};
use arbolearn::{rng::Rng, root::VisitSampler};

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cost {
    pub scheduled: usize,
    pub roots: usize,
    pub labels: usize,
    pub forward: usize,
    pub backward: usize,
    pub updates: usize,
    pub wide: usize,
    pub credit: usize,
    pub saturated: usize,
}

impl Cost {
    pub fn row(&self) -> String {
        format!(
            "{} {} {} {} {} {} {} {} {}",
            self.scheduled,
            self.roots,
            self.labels,
            self.forward,
            self.backward,
            self.updates,
            self.wide,
            self.credit,
            self.saturated
        )
    }
}

pub fn fit(job: &Job, train: &[Menu]) -> (Model, Cost) {
    let Job {
        method,
        beta,
        rate,
        seed,
    } = *job;
    let mut cost = Cost::default();
    if matches!(method, Prior | Power) {
        return (Model::Power(if method == Prior { 1. } else { rate }), cost);
    }
    assert!(rate > 0. && rate.is_finite());
    let mut rng = Rng::new(seed);
    let init = rng.next_u64();
    let mut shuffle = Rng::new(rng.next_u64());
    let mut weights = Weights::new(init);
    let mut optimizer = Adam::default();
    let mut regression = Fit::default();
    let mut order: Vec<_> = (0..train.len()).collect();
    shuffle.shuffle(&mut order);
    let (lo, hi) = bounds(beta);
    assert_eq!(train.len() % 8, 0);
    for batch in order.chunks_exact(8) {
        let mut grad = Weights::default();
        let mut active = false;
        for &index in batch {
            let rows = &train[index].rows;
            let n = rows.len();
            let [schedule, pair, other, offset] = streams(&mut rng);
            let plan = if method.dense() {
                None
            } else {
                let mut prior: VisitSampler = rows.iter().map(|v| v.count).collect();
                let request = prior
                    .posterior(K, lo..=hi, &mut Rng::new(schedule))
                    .unwrap();
                cost.scheduled += request.slots().len();
                Some(request)
            };
            let slots: Vec<_> = if method.quota() {
                cost.credit += plan.as_ref().unwrap().slots().len();
                if cost.credit < n {
                    continue;
                }
                cost.credit -= n;
                (0..n).collect()
            } else if method.dense() {
                (0..n).collect()
            } else if method.top() {
                let mut ranked: Vec<_> = (0..n).collect();
                ranked.sort_unstable_by_key(|&j| (std::cmp::Reverse(rows[j].count), j));
                ranked.truncate(plan.as_ref().unwrap().slots().len());
                ranked
            } else {
                plan.as_ref().unwrap().slots().to_vec()
            };
            let total = rows.iter().map(|v| v.count).sum();
            let counts: Vec<_> = slots.iter().map(|&j| rows[j].count).collect();
            let x: Vec<_> = slots.iter().map(|&j| rows[j].target[beta - 1]).collect();
            cost.roots += 1;
            cost.labels += x.len();
            let features: Vec<_> = slots
                .iter()
                .map(|&j| input(&rows[j].features, method))
                .collect();
            if method.ridge() {
                let masses = adjusted(&counts, total, beta, if method == Ridge { K } else { 0 });
                let target: Vec<_> = x.iter().map(|&z| (z as f64).ln()).collect();
                regression.add(&features, &target, &distribution(&x, &masses));
                continue;
            }
            active = true;
            let forward: Vec<_> = features
                .iter()
                .map(|input| weights.forward(input, beta))
                .collect();
            cost.forward += forward.len();
            let m: Vec<_> = forward.iter().map(|f| f.score).collect();
            cost.saturated += m.iter().filter(|&&s| s == lo || s == hi).count();
            let scores = Scores {
                request: plan.as_ref(),
                m: &m,
                x: &x,
                counts: &counts,
                total,
                beta,
                k: K,
            };
            let (gradient, wide) = scores.gradient(method, [pair, other, offset]);
            cost.wide += usize::from(wide);
            assert_eq!(gradient.len(), x.len());
            for (i, w) in gradient.into_iter().enumerate() {
                if w != 0. {
                    weights.backward(beta, &features[i], &forward[i], w, &mut grad);
                    cost.backward += 1;
                }
            }
        }
        if active {
            optimizer.step(&mut weights, &grad, rate);
        }
    }
    cost.updates = optimizer.updates as usize;
    if !method.dense() {
        assert_eq!(cost.labels + cost.credit, cost.scheduled);
    }
    assert!(cost.backward <= cost.forward);
    let model = if method.ridge() {
        Model::Linear(regression.solve(rate))
    } else {
        Model::Neural(Box::new(weights), method)
    };
    (model, cost)
}
