use super::*;
use crate::rl::{Env, PolicyBatch, Runner, Step, step_batch};
use crate::root::{PolicyCost, PriorValue};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Ok,
    Swap,
    Count,
    Fail,
}

struct Probe {
    mode: Mode,
    calls: usize,
    resets: usize,
}

fn project(row: &[i32; 2]) -> Result<i32, &'static str> {
    let [x, _] = *row;
    (x != 0).then_some(x).ok_or("zero")
}

fn actor(mode: Mode) -> Probe {
    Probe {
        mode,
        calls: 0,
        resets: 0,
    }
}

type Seen = (usize, bool, u64);

fn cost() -> PolicyCost {
    PolicyCost::from_units(0, PriorValue::Soft, 0.5, false).unwrap()
}

impl Policy<i32> for Probe {
    type Action = i32;
    type Info = u64;
    type Error = ();
    fn reset(&mut self) {
        self.resets += 1;
    }
    fn act(&mut self, &x: &i32, rng: &mut Rng) -> Result<Decision<i32, u64>, ()> {
        self.calls += 1;
        let info = rng.next_u64();
        if self.mode == Mode::Fail {
            return Err(());
        }
        Ok(Decision { action: x, info })
    }
    fn act_with_cost(&mut self, x: &i32, rng: &mut Rng) -> Result<PricedDecision<i32, u64>, ()> {
        Ok((self.act(x, rng)?, cost()))
    }
}

impl BatchPolicy<i32> for Probe {
    type Action = i32;
    type Info = Seen;
    type Error = ();
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<i32>],
    ) -> Result<Vec<Decision<i32, Seen>>, ()> {
        self.act_batch_with_costs(inputs)
            .map(PolicyBatch::into_estimates)
    }
    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<i32>],
    ) -> Result<PricedDecisions<i32, Seen>, ()> {
        self.calls += 1;
        let mut rows = inputs
            .iter_mut()
            .map(|input| {
                let key = (input.lane(), input.first());
                let (&action, rng) = input.parts();
                (
                    Decision {
                        action,
                        info: (key.0, key.1, rng.next_u64()),
                    },
                    cost(),
                )
            })
            .collect::<Vec<_>>();
        match self.mode {
            Mode::Ok => {}
            Mode::Fail => return Err(()),
            Mode::Swap => inputs.reverse(),
            Mode::Count => {
                rows.pop();
            }
        }
        Ok(rows.into_iter().collect())
    }
}

#[test]
fn scalar_projection_preserves_charges_and_only_commits_on_success() {
    let mut mapped = MappedPolicy::new(actor(Mode::Fail), project);
    let mut rng = Rng::new(91);
    mapped.reset();
    assert_eq!(mapped.policy.resets, 1);
    assert_eq!(
        mapped.act(&[0, 12], &mut rng),
        Err(MapError::Observation {
            row: 0,
            error: "zero"
        })
    );
    assert_eq!(mapped.policy.calls, 0);
    assert_eq!(mapped.act(&[1, 12], &mut rng), Err(MapError::Policy(())));
    mapped.policy.mode = Mode::Ok;
    let (choice, charge) = mapped.act_with_cost(&[3, -10], &mut rng).unwrap();
    let mut trial = Rng::new(91);
    assert_eq!(
        (choice.action, choice.info, charge),
        (3, trial.next_u64(), cost())
    );
    assert_eq!(rng.next_u64(), trial.next_u64());
}

#[test]
fn a_rejected_batch_keeps_the_observations_and_streams_together() {
    let mut policy = MappedPolicy::new(actor(Mode::Ok), project);
    let mut inputs = BatchInput::for_reanalysis([(31, &[7, 6]), (6, &[0, 3])]);
    assert_eq!(
        policy.act_batch(&mut inputs),
        Err(MapError::Observation {
            row: 1,
            error: "zero"
        })
    );
    assert!(policy.act_batch(&mut []).unwrap().is_empty());
    assert_eq!(policy.policy.calls, 0);
    let mut inputs = BatchInput::for_reanalysis([(31, &[7, 6]), (6, &[-4, 3])]);
    for (mode, error) in [
        (Mode::Swap, MapError::Order),
        (
            Mode::Count,
            MapError::Count {
                expected: 2,
                received: 1,
            },
        ),
        (Mode::Fail, MapError::Policy(())),
    ] {
        policy.policy.mode = mode;
        assert_eq!(policy.act_batch(&mut inputs), Err(error));
    }
    policy.policy.mode = Mode::Ok;
    let priced = policy.act_batch_with_costs(&mut inputs).unwrap();
    assert_eq!(priced.len(), 2);
    for (i, ((decision, charge), raw)) in priced.into_rows().zip(&mut inputs).enumerate() {
        let (seed, row) = if i == 0 { (31, [7, 6]) } else { (6, [-4, 3]) };
        let mut trial = Rng::new(seed);
        assert_eq!(decision.info, (i, true, trial.next_u64()));
        assert_eq!(raw.observation(), &row);
        assert_eq!(decision.action, project(&row).unwrap());
        assert_eq!(raw.parts().1.next_u64(), trial.next_u64());
        assert_eq!(charge, cost());
    }
}

#[test]
fn batch_collection_preserves_the_richer_state_and_episode_boundaries() {
    struct Task;
    impl Env for Task {
        type Observation = [i32; 2];
        type Action = i32;
        type Reward = f64;
        type Error = ();
        fn reset(&mut self, _: &mut Rng) -> Result<[i32; 2], ()> {
            Ok([1, 71])
        }
        fn step(&mut self, a: &i32, _: &mut Rng) -> Result<Step<[i32; 2]>, ()> {
            Ok(if *a == 1 {
                Step::new([2, -9], 0.)
            } else {
                Step::terminal([0, -8], 1.)
            })
        }
    }
    let mut runners = [Runner::new(Task, 5), Runner::new(Task, 10)];
    let mut policy = MappedPolicy::new(actor(Mode::Ok), project);
    let mut rows = Vec::new();
    for (first, obs) in [(true, [1, 71]), (false, [2, -9]), (true, [1, 71])] {
        step_batch(&mut runners, &mut policy, &mut rows).unwrap();
        assert_eq!(rows.len(), 2);
        for (i, t) in rows.iter().enumerate() {
            assert_eq!(t.observation, obs);
            assert_eq!(t.action, project(&obs).unwrap());
            assert_eq!((t.info.0, t.info.1), (i, first));
        }
    }
}
