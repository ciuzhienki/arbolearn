use super::*;

#[derive(Default)]
struct Decisions {
    calls: usize,
    fail: bool,
    short: bool,
    reverse: bool,
}

type Chosen = Decision<f64, (bool, u64)>;

fn choose(observation: u64, first: bool, rng: &mut Rng) -> Chosen {
    Decision {
        action: (observation % 11) as f64,
        info: (first, rng.next_u64()),
    }
}

impl BatchPolicy<u64> for Decisions {
    type Action = f64;
    type Info = (bool, u64);
    type Error = &'static str;

    fn act_batch(&mut self, inputs: &mut [BatchInput<u64>]) -> Result<Vec<Chosen>, Self::Error> {
        self.calls += 1;
        let mut rows = inputs
            .iter_mut()
            .map(|item| {
                let first = item.first();
                let (obs, rng) = item.parts();
                choose(*obs, first, rng)
            })
            .collect::<Vec<_>>();
        if self.reverse {
            inputs.reverse();
        }
        if self.fail {
            return Err("invalid");
        }
        if self.short {
            rows.pop();
        }
        Ok(rows)
    }
}

fn streams() -> Vec<Runner<Process>> {
    (1..=4)
        .map(|i| {
            Runner::new(Process::default(), 60 + i as u64)
                .with_time_limit(NonZeroUsize::new(i).unwrap())
        })
        .collect()
}

#[test]
fn changing_episode_lengths_match_independent_streams() {
    let mut runners = streams();
    let mut reference = streams();
    let mut policy = Decisions::default();
    let mut rows = Vec::new();
    for t in 0..32 {
        step_batch(&mut runners, &mut policy, &mut rows).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(policy.calls, t + 1);
        for (i, lane) in reference.iter_mut().enumerate() {
            let first = t % (i + 1) == 0;
            let single = lane
                .step(&mut |obs: &u64, rng: &mut Rng| Ok::<_, Infallible>(choose(*obs, first, rng)))
                .unwrap();
            assert_eq!(single, rows[i]);
        }
    }
    step_batch::<Process, _>(&mut [], &mut policy, &mut rows).unwrap();
    assert!(rows.is_empty());
    assert_eq!(policy.calls, 32);
}

#[test]
fn reset_and_policy_failures_do_not_spend_an_action_or_its_random_draw() {
    let mut runners = streams();
    runners[1].env.fail_reset = true;
    let mut policy = Decisions::default();
    let mut rows = Vec::new();
    assert_eq!(
        step_batch(&mut runners, &mut policy, &mut rows),
        Err(BatchError::Lane {
            index: 1,
            error: RunError::Reset("offline")
        })
    );
    assert_eq!(policy.calls, 0);
    assert!(runners[0].current().is_some());
    assert!(runners[2].current().is_none());
    policy.fail = true;
    assert_eq!(
        step_batch(&mut runners, &mut policy, &mut rows),
        Err(BatchError::Policy("invalid"))
    );
    assert!(rows.is_empty());
    policy.fail = false;
    policy.short = true;
    assert_eq!(
        step_batch(&mut runners, &mut policy, &mut rows),
        Err(BatchError::Count {
            expected: 4,
            received: 3
        })
    );
    assert!(runners.iter().all(|r| r.env().steps == 0));
    let draws: Vec<_> = runners
        .iter()
        .map(|r| r.actions.clone().next_u64())
        .collect();
    policy.short = false;
    step_batch(&mut runners, &mut policy, &mut rows).unwrap();
    assert!(
        rows.iter()
            .zip(draws)
            .all(|(r, draw)| r.info == (true, draw))
    );
    assert_eq!(runners[0].env().starts, 1);
}

#[test]
fn a_real_failure_returns_the_valid_prefix_and_allows_suffix_retry() {
    let mut runners = streams();
    let mut policy = Decisions::default();
    let mut rows = Vec::new();
    runners[1].env.fail_move = true;
    assert_eq!(
        step_batch(&mut runners, &mut policy, &mut rows),
        Err(BatchError::Lane {
            index: 1,
            error: RunError::Step("stopped")
        })
    );
    let mut expected = Vec::new();
    step_batch(&mut streams(), &mut policy, &mut expected).unwrap();
    assert_eq!(rows, expected[..1]);
    assert!(runners[1].current().is_none());
    assert!(
        runners[2..]
            .iter()
            .all(|lane| lane.current().is_some() && lane.env().steps == 0)
    );
    step_batch(&mut runners[2..], &mut policy, &mut rows).unwrap();
    assert_eq!(rows, expected[2..]);
    let mut scalar = Controller::default();
    runners[1].step(&mut scalar).unwrap();
    assert_eq!(scalar.starts, 1);
}

#[test]
fn reordered_inputs_cannot_move_an_observation_or_action_stream_between_runners() {
    let mut runners = streams();
    let mut rows = Vec::new();
    let mut policy = Decisions {
        reverse: true,
        ..Decisions::default()
    };
    for fail in [false, true] {
        policy.fail = fail;
        assert_eq!(
            step_batch(&mut runners, &mut policy, &mut rows),
            Err(BatchError::Order)
        );
        assert!(rows.is_empty() && runners.iter().all(|r| r.env().steps == 0));
    }
    let mut expected = Vec::new();
    step_batch(&mut streams(), &mut Decisions::default(), &mut expected).unwrap();
    step_batch(&mut runners, &mut Decisions::default(), &mut rows).unwrap();
    assert_eq!(rows, expected);
}

#[test]
fn rollouts_are_chronological_per_lane_and_keep_a_partial_step() {
    let mut runners = streams();
    let mut policy = Decisions::default();
    let mut lanes = Vec::new();
    collect_batch(&mut runners, &mut policy, 10, &mut lanes).unwrap();
    assert_eq!(lanes.len(), 4);
    for (i, lane) in lanes.iter().enumerate() {
        assert_eq!(lane.len(), 10);
        for (j, row) in lane.iter().enumerate() {
            assert_eq!(row.info.0, j % (i + 1) == 0);
        }
    }
    collect_batch(&mut runners, &mut policy, 0, &mut lanes).unwrap();
    assert!(lanes.iter().all(Vec::is_empty));
    runners[2].env.fail_move = true;
    assert!(collect_batch(&mut runners, &mut policy, 3, &mut lanes).is_err());
    assert_eq!(lanes.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 0, 0]);
    collect_batch::<Process, _>(&mut [], &mut policy, 3, &mut lanes).unwrap();
    assert!(lanes.is_empty());
}

#[test]
fn replay_decisions_start_fresh_and_preserve_observation_seed_pairs() {
    let roots = [(91, &6), (76, &3), (17, &6)];
    let mut policy = Decisions::default();
    assert_eq!(reanalyze(&mut policy, []).unwrap(), []);
    assert_eq!(policy.calls, 0);
    let labels = reanalyze(&mut policy, roots).unwrap();
    assert_eq!(policy.calls, 1);
    assert_ne!(labels[0].info, labels[2].info);
    for ((seed, &state), label) in roots.iter().copied().zip(&labels) {
        assert_eq!(*label, choose(state, true, &mut Rng::new(seed)));
    }
    assert_eq!(
        reanalyze(&mut policy, roots.into_iter().rev()).unwrap(),
        labels.into_iter().rev().collect::<Vec<_>>()
    );
    policy.fail = true;
    assert_eq!(
        reanalyze(&mut policy, roots),
        Err(BatchError::Policy("invalid"))
    );
    policy.fail = false;
    policy.short = true;
    assert_eq!(
        reanalyze(&mut policy, roots),
        Err(BatchError::Count {
            expected: 3,
            received: 2
        })
    );
    policy.reverse = true;
    assert_eq!(reanalyze(&mut policy, roots), Err(BatchError::Order));
}

#[test]
fn limited_reanalysis_keeps_absolute_lanes_seeds_and_local_count_errors() {
    struct Check {
        next: usize,
        short: bool,
    }
    impl BatchPolicy<u64> for Check {
        type Action = f64;
        type Info = (bool, u64);
        type Error = Infallible;
        fn act_batch(
            &mut self,
            inputs: &mut [BatchInput<u64>],
        ) -> Result<Vec<Chosen>, Self::Error> {
            assert_eq!(inputs.len(), if self.next == 4 { 1 } else { 2 });
            for input in &*inputs {
                assert_eq!(input.lane(), self.next);
                assert!(input.first());
                self.next += 1;
            }
            let mut policy = Decisions {
                short: self.short && self.next == 4,
                ..Default::default()
            };
            Ok(policy.act_batch(inputs).unwrap())
        }
    }
    let roots = [(21, &8), (23, &8), (25, &0), (29, &1), (27, &3)];
    let mut check = Check {
        next: 0,
        short: false,
    };
    let limit = NonZeroUsize::new(2);
    assert!(
        reanalyze_in_batches(&mut check, [], limit)
            .unwrap()
            .is_empty()
    );
    let split = reanalyze_in_batches(&mut check, roots, limit).unwrap();
    assert_eq!(check.next, 5);
    assert_eq!(split, reanalyze(&mut Decisions::default(), roots).unwrap());
    let mut check = Check {
        next: 0,
        short: true,
    };
    assert_eq!(
        reanalyze_in_batches(&mut check, roots, limit),
        Err(BatchError::Count {
            expected: 2,
            received: 1
        })
    );
    assert_eq!(check.next, 4);
}
