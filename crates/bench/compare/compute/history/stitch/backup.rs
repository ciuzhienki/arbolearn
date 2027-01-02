//! Project once per distinct live state. All selection precedes the reverse pass.
use super::{Obs, Result, timed};
use crate::sample::{Batch, Edge};
use arbolearn::rl::control::EpsilonGreedy;
use arbolearn_burn::{Dqn, Mlp};
use serde_json::{Value, json};

const EMPTY: usize = 3;

fn greedy(q: &[f64]) -> usize {
    assert_eq!(q.len(), 3);
    assert!(q.iter().all(|v| v.is_finite()));
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a })
}

fn average(xs: impl Iterator<Item = f32>) -> Option<f32> {
    let (v, k) = xs.fold((0., 0u32), |(v, k), x| (v + f64::from(x), k + 1));
    (k > 0).then(|| (v / f64::from(k)) as f32)
}

fn backup(edge: &Edge, discount: f32, values: &[f32]) -> f32 {
    edge.next
        .map_or(edge.reward, |j| edge.reward + discount * values[j])
}

impl Batch {
    fn required(&self, rule: u8, policy: &[usize]) -> Vec<usize> {
        let mut need = vec![false; self.rows.len()];
        for &i in &self.live {
            let mut matched = false;
            for edge in &self.rows[i] {
                if edge.action == policy[i] {
                    matched = true;
                    if rule == b'T'
                        && let Some(k) = edge.next
                    {
                        need[k] = true;
                    }
                }
            }
            need[i] |= rule == b'D' || !matched;
        }
        (0..need.len()).filter(|&k| need[k]).collect()
    }

    fn targets(&self, rule: u8, discount: f32, policy: &[usize], frozen: &[f32]) -> Vec<f64> {
        let mut values = frozen.to_vec();
        let mut labels = vec![[0.; 3]; self.rows.len()];
        for (i, group) in self.rows.iter().enumerate().rev() {
            let ys = group.map(|e| backup(&e, discount, &values));
            labels[i] = ys;
            if rule != b'D' && policy[i] != EMPTY {
                let matched = group.iter().zip(ys).filter(|(e, _)| e.action == policy[i]);
                if let Some(mean) = average(matched.map(|(e, y)| {
                    if rule == b'T' {
                        backup(e, discount, frozen)
                    } else {
                        y
                    }
                })) {
                    values[i] = mean;
                }
            }
        }
        labels.into_iter().flatten().map(f64::from).collect()
    }
}

pub struct Step<'a> {
    pub model: &'a Dqn<Mlp>,
    pub query: &'a [Obs],
    pub discount: f32,
    pub immediate: bool,
    pub rule: u8,
}

pub struct Labels {
    pub y: Vec<f64>,
    pub policy: String,
    pub target_inputs: usize,
    pub evidence: Option<Value>,
}

impl Step<'_> {
    pub fn apply(&self, batch: &Batch, ns: &mut [u128], witness: bool) -> Result<Labels> {
        let online = timed(&mut ns[0], || {
            let query: Vec<_> = batch.live.iter().map(|&i| &self.query[i]).collect();
            self.model.policy(EpsilonGreedy::GREEDY).values(&query)
        })?;
        let (policy, need) = timed(&mut ns[1], || {
            let mut policy = vec![EMPTY; batch.rows.len()];
            for (&i, q) in batch.live.iter().zip(&online) {
                policy[i] = greedy(q);
            }
            let need = if self.immediate {
                vec![]
            } else if self.rule == b'D' {
                batch.live.clone()
            } else {
                batch.required(self.rule, &policy)
            };
            (policy, need)
        });
        let direct = self.immediate || need.is_empty();
        let frozen = if direct {
            vec![]
        } else {
            timed(&mut ns[2], || {
                let query: Vec<_> = need.iter().map(|&i| &self.query[i]).collect();
                self.model
                    .target_policy(EpsilonGreedy::GREEDY)
                    .values(&query)
            })?
        };
        let y = timed(&mut ns[1], || {
            assert!(frozen.iter().flatten().all(|x| x.is_finite()));
            let mut values = vec![f32::NAN; policy.len()];
            if self.immediate {
                for (&i, q) in batch.live.iter().zip(&online) {
                    values[i] = q[policy[i]] as f32;
                }
            } else {
                for (&i, q) in need.iter().zip(&frozen) {
                    values[i] = q[policy[i]] as f32;
                }
            }
            batch.targets(self.rule, self.discount, &policy, &values)
        });
        assert!(y.iter().all(|v| v.is_finite()));
        let evidence = witness.then(|| {
            json!([
                super::bits(&online.concat()),
                super::bits(&frozen.concat()),
                super::bits(&y)
            ])
        });
        let policy = policy
            .into_iter()
            .map(|x| (b'0' + x as u8) as char)
            .collect();
        Ok(Labels {
            y,
            policy,
            target_inputs: frozen.len(),
            evidence,
        })
    }
}

pub fn check() {
    let edge = |a, r, n| Edge {
        action: a,
        reward: r,
        next: n,
    };
    let batch = Batch {
        rows: vec![
            [edge(0, 0., Some(1)); 3],
            [edge(1, 1., Some(2)); 3],
            [edge(2, 2., None), edge(2, 3., None), edge(2, 4., None)],
        ],
        live: vec![1, 2],
    };
    let scores = [0., 6., 8.];
    let pi = [EMPTY, 1, 2];
    for (kind, x, need) in [
        (b'D', 3., vec![1, 2]),
        (b'T', 2.5, vec![2]),
        (b'J', 1.25, vec![]),
    ] {
        assert_eq!(batch.targets(kind, 0.5, &pi, &scores)[0], x);
        assert_eq!(batch.required(kind, &pi), need);
        let absent = [EMPTY, 0, 1];
        assert_eq!(
            batch.targets(kind, 0.5, &absent, &scores),
            batch.targets(b'D', 0.5, &pi, &scores)
        );
    }
    assert_eq!(batch.targets(b'J', 0.5, &[EMPTY, 1, 1], &scores)[0], 2.5);
    assert_eq!(greedy(&[1., 1., 0.]), 0);
    assert_eq!(average([1., 1. + f32::EPSILON].into_iter()), Some(1.));
}
