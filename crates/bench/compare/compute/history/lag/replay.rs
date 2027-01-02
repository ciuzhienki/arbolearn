//! Generate one shared tape, with no access to model selection labels.

use super::{BUDGETS, ErrorResult, Input, TRAIN, Table, ns, planning, sampling, task};
use crate::dqn::{DqnConfig, Rule, plan::MlpSchedule};
use arbolearn::rl::{Discrete, Step, Transition};
use serde_json::{Value, json};
use std::time::Instant;

pub struct Data {
    pub schedule: MlpSchedule,
    pub observed: Vec<[u8; 20]>,
    pub query: Vec<f32>,
    pub evidence: Value,
    pub times: Value,
}

fn coordinates(xs: &[f64; 5], blind: bool) -> Vec<f64> {
    if blind {
        (0..task::TEST).map(task::midpoint).collect()
    } else {
        (0..TRAIN).map(|i| xs[i / 6]).collect()
    }
}

fn views(xs: &[f64; 5], blind: bool) -> Vec<[f32; 3]> {
    let rows = if blind {
        TRAIN..TRAIN + task::TEST
    } else {
        0..TRAIN
    };
    rows.map(|i| task::encode(i, xs).map(|x| x as f32))
        .collect()
}

fn plan(data: &Table, xs: [f64; 5], blind: bool) -> (Value, Value) {
    let mut ns = [0; 8];
    let model = super::timed(&mut ns[0], || planning::complete(xs, data));
    let pool = super::timed(&mut ns[1], || planning::pool(data));
    let plans = planning::Plans::new(xs, &pool, &model, &mut ns[2..5]);
    let coords = coordinates(&xs, blind);
    let decisions: Vec<Vec<u8>> = (0..3)
        .map(|m| {
            super::timed(&mut ns[5 + m], || {
                coords
                    .iter()
                    .enumerate()
                    .map(|(row, &x)| plans.act(m, row, x, blind))
                    .collect()
            })
        })
        .collect();
    (json!(decisions), json!(&ns[..8]))
}

pub fn generate(request: &Input) -> ErrorResult<Data> {
    let start = Instant::now();
    let [replay, initial, layout, mask] = request.seeds;
    let xs = task::support(layout);
    let generator = sampling::Generator::new(
        xs,
        [replay, initial, layout, mask, 0],
        1,
        request.throughput,
        false,
    );
    let mut order = Vec::new();
    generator.describe(&mut order);
    assert_eq!(order.len(), 95);
    let visible: Vec<_> = order[5..].chunks_exact(3).map(|a| a[0]).collect();
    let inputs = views(&xs, false);
    let query = views(&xs, request.blind).into_iter().flatten().collect();
    let config = DqnConfig {
        rule: Rule::Double,
        learning_rate: 0.004,
        gamma: task::GAMMA,
        sync_every: 28,
    };
    let mut schedule = MlpSchedule::new(3, 3, config)?;
    let mut observed = Vec::new();
    let mut outcomes = Vec::new();
    let mut tables = Vec::new();
    let mut times = Vec::new();
    let mut data = [(0., 0, 0); 90];
    let mut sample_ns = 0;
    let mut table_ns = 0;
    for t in 1..=BUDGETS[1] {
        let batch = super::timed(&mut sample_ns, || generator.sample(t - 1));
        let mut following = Vec::new();
        let mut bits = 0u32;
        let mut rows = Vec::with_capacity(TRAIN);
        for (i, group) in batch.iter().enumerate() {
            let a = usize::from(visible[i]);
            let item = group[a];
            assert_eq!(group.iter().filter(|x| x.reward.is_finite()).count(), 1);
            assert!(item.reward.is_finite());
            // On terminal rows the observed reward identifies the binary outcome.
            let y = if let Some(j) = item.next {
                j % 2
            } else if request.throughput {
                usize::from(item.reward >= 0.)
            } else {
                usize::from(item.reward > 0.)
            };
            let reward = if request.throughput {
                0.16 * a as f64 - 0.06 * f64::from(a == 2) + 0.20 * (i % 2) as f64
                    - (1 - y) as f64 * (0.25 + 0.25 * (i / 2 % 3) as f64)
            } else {
                y as f64 - 0.18 * a as f64
            };
            assert_eq!(item.reward, reward);
            bits |= (y as u32) << i;
            let next = if let Some(j) = item.next {
                assert!(i % 6 < 4);
                assert_eq!(j, i / 2 * 2 + 2 + y);
                following.push(visible[j]);
                Step::new(Discrete::new(inputs[j], [0, 1, 2]), item.reward)
            } else {
                assert!(i % 6 >= 4);
                Step::terminal(Discrete::new([0.; 3], []), item.reward)
            };
            rows.push(Transition {
                observation: Discrete::new(inputs[i], [0, 1, 2]),
                action: a,
                next,
                info: (),
            });
        }
        schedule.push(&rows.iter().collect::<Vec<_>>())?;
        observed.push(following.try_into().expect("twenty live backups"));
        outcomes.push(bits);
        super::timed(&mut table_ns, || sampling::accumulate(&mut data, &batch));
        if BUDGETS.contains(&t) {
            let (decisions, clocks) = plan(&data, xs, request.blind);
            tables.push(decisions);
            times.push(json!([table_ns, clocks]));
        }
    }
    let setup_ns = ns(start);
    Ok(Data {
        schedule,
        observed,
        query,
        evidence: json!({"visible":visible,"outcomes":outcomes,"plans":tables}),
        times: json!({"setup":setup_ns,"sampling":sample_ns,"plans":times}),
    })
}
