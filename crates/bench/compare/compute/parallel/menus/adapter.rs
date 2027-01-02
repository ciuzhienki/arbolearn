// Compile this client against each physical device library.

use crate::{Digest, Input, View};
use arbolearn::rl::{
    BatchError, BatchInput, BatchPolicy, Decision, Policy, planning::Play, reanalyze,
};
use arbolearn::rng::Rng;
use d::{Config, Edge, Error, Outcome, Planner, Root, State, Table};
use std::time::Instant;

type Choice = Decision<usize, Outcome>;

pub fn table(task: &Input) -> Table {
    let states = task
        .table
        .iter()
        .enumerate()
        .map(|(state, slots)| State {
            player: state % 2,
            chance: task.chance_child && state == 1,
            value: vec![0.25, -0.125],
            actions: slots
                .iter()
                .map(|e| {
                    e.as_ref().map(|e| Edge {
                        child: e.child,
                        prior: e.weight,
                        discount: 0.875,
                        reward: vec![e.reward, -e.reward],
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&states).unwrap()
}

pub fn config(t: &Input) -> Config {
    Config {
        budget: t.budget,
        seed: t.seed,
        gumbel_scale: t.noise,
        ..Config::default()
    }
}

fn append(out: &mut Vec<u64>, choice: &Choice, obs: &View, task: &Input) {
    let v = &choice.info;
    let recommendation = v.action.unwrap();
    assert!(obs.actions.contains(&choice.action) && obs.actions.contains(&recommendation));
    assert_eq!(v.visits.len(), task.width);
    let visits = if obs.actions.len() == 1 {
        0
    } else {
        task.budget
    };
    assert_eq!(v.visits.iter().sum::<u32>(), visits);
    assert_eq!(v.improved.len(), task.width);
    assert_eq!(v.qvalues.len(), task.width);
    out.extend([choice.action as u64, recommendation as u64]);
    out.extend(v.visits.iter().copied().map(u64::from));
    let mut reals = |values: &[f64], n| {
        assert_eq!(values.len(), n);
        assert!(values.iter().all(|x| x.is_finite()));
        out.extend(values.iter().map(|v| v.to_bits()));
    };
    reals(&v.value, 2);
    reals(&v.improved, task.width);
    reals(&v.policy_value, 2);
    for (i, q) in v.qvalues.iter().enumerate() {
        reals(q, 2);
        if !obs.actions.contains(&i) {
            assert_eq!(v.visits[i], 0);
            assert_eq!(v.improved[i], 0.);
            assert!(q.iter().all(|&x| x == 0.));
        }
    }
}

fn flatten(task: &Input, choices: &[Choice]) -> Vec<u64> {
    assert_eq!(choices.len(), task.rows.len());
    let mut data = Vec::with_capacity(choices.len() * (6 + 4 * task.width));
    for (c, r) in choices.iter().zip(&task.rows) {
        append(&mut data, c, r, task);
    }
    data
}

pub fn call(planner: &mut Planner<'_>, task: &Input) -> (u128, Vec<u64>) {
    if task.rows.len() == 1 {
        let start = Instant::now();
        let result = planner
            .act(&task.rows[0], &mut Rng::new(task.streams[0]))
            .unwrap();
        let ns = start.elapsed().as_nanos();
        (ns, flatten(task, &[result]))
    } else {
        let start = Instant::now();
        let result = reanalyze(planner, task.requests()).unwrap();
        let ns = start.elapsed().as_nanos();
        (ns, flatten(task, &result))
    }
}

// Observe complete random streams outside the timed call, even on policy failure.
struct Witness<'a, 'b> {
    planner: &'a mut Planner<'b>,
    streams: Vec<Rng>,
}

impl BatchPolicy<View> for Witness<'_, '_> {
    type Action = usize;
    type Info = Outcome;
    type Error = Error;
    fn act_batch(&mut self, inputs: &mut [BatchInput<View>]) -> Result<Vec<Choice>, Error> {
        let result = self.planner.act_batch(inputs);
        self.streams = inputs.iter_mut().map(|i| i.parts().1.clone()).collect();
        result
    }
}

pub fn inspect(planner: &mut Planner<'_>, task: &Input) -> Digest {
    let mut capture = Witness {
        planner,
        streams: Vec::new(),
    };
    let decisions = reanalyze(&mut capture, task.requests()).unwrap();
    let report = flatten(task, &decisions);
    let mut scalar = Vec::new();
    for ((seed, row), end) in task.requests().zip(&capture.streams) {
        let mut stream = Rng::new(seed);
        let result = capture.planner.act(row, &mut stream).unwrap();
        append(&mut scalar, &result, row, task);
        assert_eq!(stream, *end);
        if capture.planner.play != Play::Improved {
            let mut expected = Rng::new(seed);
            if task.noise > 0. {
                expected.next_u64();
            }
            assert_eq!(stream, expected);
        }
    }
    assert_eq!(scalar, report);
    (report, capture.streams)
}

// Supply the old complement explicitly. The original table search checks the mapping and the noise seed for double precision.
pub fn explicit(table: &Table, task: &Input) -> Vec<u64> {
    let cfg = config(task);
    let roots: Vec<_> = task
        .requests()
        .map(|(seed, r)| Root {
            state: r.state,
            exclude: (0..task.width).filter(|a| !r.actions.contains(a)).collect(),
            seed: (task.noise > 0.).then(|| Rng::new(seed).next_u64() ^ cfg.seed),
            budget: None,
        })
        .collect();
    let raw = table.search(&roots, cfg).unwrap();
    let decisions: Vec<_> = raw
        .into_iter()
        .map(|info| Decision {
            action: info.action.unwrap(),
            info,
        })
        .collect();
    flatten(task, &decisions)
}

pub fn rejected(task: &Input) {
    let t = table(task);
    let mut planner = t.planner(config(task));
    planner.play = Play::Improved;
    let absent = task.table[0].iter().position(Option::is_none).unwrap();
    for invalid in [
        View::new(0, vec![]),
        View::new(0, vec![task.width]),
        View::new(0, vec![task.rows[0].actions[0]; 2]),
        View::new(0, vec![absent]),
        View::new(0, vec![task.rows[0].actions[0], absent]),
        View::new(task.table.len(), vec![0]),
        View::new(task.table.len() - 1, vec![0]),
    ] {
        let mut capture = Witness {
            planner: &mut planner,
            streams: Vec::new(),
        };
        for bad in [0, 1] {
            let mut rows = [&task.rows[0]; 2];
            rows[bad] = &invalid;
            let result = reanalyze(&mut capture, [(31, rows[0]), (37, rows[1])]);
            assert!(matches!(
                result,
                Err(BatchError::Policy(Error::Root { row })) if row == bad
            ));
            assert_eq!(capture.streams, [Rng::new(31), Rng::new(37)]);
        }
    }
    let terminal = t
        .search(&[Root::new(task.table.len() - 1)], config(task))
        .unwrap();
    assert!(terminal[0].action.is_none());
}
