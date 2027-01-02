//! Recompute one masked update from the serialized optimizer, without the target cache.
use super::{Batch, CENTER, Learner, Model};

fn inputs(origin: usize, row: usize) -> [f64; 4] {
    let x = if origin == CENTER {
        0.5
    } else {
        super::task::ANCHORS.get().unwrap()[origin / 6]
    };
    [
        2. * x - 1.,
        (row / 2 % 3) as f64 - 1.,
        if row.is_multiple_of(2) { -1. } else { 1. },
        1.,
    ]
}

fn network(w: &Model, x: [f64; 4]) -> ([f64; 32], [f64; 3]) {
    let mut h = [0.; 32];
    for (i, y) in h.iter_mut().enumerate() {
        *y = (w[96 + i] + x[0] * w[i] + x[1] * w[32 + i] + x[2] * w[64 + i]).max(0.);
    }
    let q = std::array::from_fn(|a| {
        let mut result = w[224 + a];
        for j in 0..32 {
            result += h[j] * w[128 + 32 * a + j];
        }
        result
    });
    (h, q)
}

pub fn state(learner: &Learner) -> [Model; 4] {
    let mut bytes = Vec::new();
    learner.write(&mut bytes).unwrap();
    let (words, end) = bytes.as_chunks::<8>();
    assert!(end.is_empty() && words.len() == 909);
    assert_eq!(u64::from_le_bytes(words[0]) as usize, learner.step);
    std::array::from_fn(|i| std::array::from_fn(|k| f64::from_le_bytes(words[1 + 227 * i + k])))
}

pub fn verify(
    mut state_before: [Model; 4],
    after: &Learner,
    observations: &Batch,
    location: Option<usize>,
) {
    let [w, m, v, target] = &mut state_before;
    let mut g = [0.; 227];
    for (i, actions) in observations.iter().enumerate() {
        let origin = location.unwrap_or(i);
        let x = inputs(origin, i);
        let (hidden, q) = network(w, x);
        let a = actions.iter().position(|x| x.reward.is_finite()).unwrap();
        let sample = actions[a];
        let mut y = sample.reward;
        if let Some(next) = sample.next {
            assert!(next > i && next / 6 == i / 6 && next / 2 == i / 2 + 1);
            let future = inputs(origin, next);
            let (_, prediction) = network(w, future);
            let best = prediction.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let j = prediction.iter().position(|&q| q == best).unwrap();
            y += 0.95 * network(target, future).1[j];
        } else {
            assert!(i % 6 >= 4);
        }
        let slope = (q[a] - y).clamp(-1., 1.) * 3.;
        g[224 + a] += slope;
        for (j, h) in hidden.iter().enumerate() {
            let head = 128 + 32 * a + j;
            g[head] += h * slope;
            if *h > 0. {
                for (k, input) in x.iter().enumerate() {
                    g[32 * k + j] += input * (w[head] * slope);
                }
            }
        }
    }
    let t = after.step as i32;
    for i in 0..227 {
        let slope = g[i] / 90.;
        m[i] = 0.9 * m[i] + 0.1 * slope;
        v[i] = 0.999 * v[i] + 0.001 * slope * slope;
        let mu = m[i] / (1. - 0.9_f64.powi(t));
        let second = v[i] / (1. - 0.999_f64.powi(t));
        w[i] -= 0.004 * mu / (second.sqrt() + 1e-8);
    }
    if after.step.is_multiple_of(28) {
        *target = *w;
    }
    for (expected, actual) in state_before
        .into_iter()
        .flatten()
        .zip(state(after).into_iter().flatten())
    {
        assert!((expected - actual).abs() < 1e-12);
    }
}
