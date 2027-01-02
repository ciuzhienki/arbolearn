use super::*;
use crate::rl::{Step, collect_batch};
use crate::rng::Rng;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::{Arc, Barrier};

#[derive(Clone, Default)]
struct Task {
    value: u64,
    reset_fails: bool,
    step_fails: bool,
    panic: bool,
    barrier: Option<Arc<Barrier>>,
}

impl Env for Task {
    type Observation = u64;
    type Action = u64;
    type Reward = f64;
    type Error = &'static str;
    fn reset(&mut self, rng: &mut Rng) -> Result<u64, Self::Error> {
        if std::mem::take(&mut self.reset_fails) {
            return Err("reset");
        }
        self.value = rng.next_u64();
        Ok(self.value)
    }
    fn step(&mut self, &action: &u64, rng: &mut Rng) -> Result<Step<u64>, Self::Error> {
        if let Some(barrier) = self.barrier.take() {
            barrier.wait();
        }
        assert!(!self.panic, "deliberate worker panic");
        if std::mem::take(&mut self.step_fails) {
            return Err("step");
        }
        self.value = self.value.rotate_right(7) ^ action ^ rng.next_u64();
        Ok(if self.value.is_multiple_of(5) {
            Step::terminal(self.value, 4.0)
        } else {
            Step::new(self.value, -1.0)
        })
    }
}

#[derive(Default)]
struct Policy {
    bad_order: bool,
    reject: bool,
    missing: bool,
    calls: usize,
}

type Metadata = Rc<(usize, bool)>;

impl BatchPolicy<u64> for Policy {
    type Action = u64;
    type Info = Metadata;
    type Error = ();
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<u64>],
    ) -> Result<Vec<Decision<u64, Metadata>>, ()> {
        self.calls += 1;
        let mut decisions: Vec<_> = inputs
            .iter_mut()
            .map(|i| Decision {
                info: Rc::new((i.lane(), i.first())),
                action: i.parts().1.next_u64(),
            })
            .collect();
        if self.bad_order {
            inputs.reverse();
        }
        if self.missing {
            decisions.clear();
        }
        if self.reject {
            return Err(());
        }
        Ok(decisions)
    }
}

fn runners(n: usize) -> Vec<Runner<Task>> {
    (0..n)
        .map(|i| {
            Runner::new(Task::default(), i as u64)
                .with_time_limit(NonZeroUsize::new(i + 1).unwrap())
        })
        .collect()
}

#[test]
fn parallel_collection_preserves_streams_boundaries_and_non_send_policy_data() {
    let mut reference = runners(7);
    let mut pool = RunnerPool::new(reference.clone()).unwrap();
    let mut actor = Policy::default();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for n in [0, 1, 100, 4, 0, 8] {
        pool.collect(&mut actor, n, &mut a).unwrap();
        collect_batch(&mut reference, &mut Policy::default(), n, &mut b).unwrap();
        assert_eq!(a, b);
    }
    assert_eq!(actor.calls, 113);
    for (r, expected) in pool.into_runners().into_iter().zip(reference) {
        assert_eq!(r.unwrap().state(), expected.state());
    }
    let mut empty = RunnerPool::new(runners(0)).unwrap();
    empty.collect(&mut actor, 9, &mut a).unwrap();
    assert!(a.is_empty());
    assert!(empty.replace(0, Runner::new(Task::default(), 0)).is_err());
}

#[test]
fn cancel_restores_observations_and_action_streams() {
    let mut pool = RunnerPool::new(runners(3)).unwrap();
    let mut rows = Vec::new();
    for mut actor in [
        Policy {
            bad_order: true,
            ..Policy::default()
        },
        Policy {
            reject: true,
            ..Policy::default()
        },
        Policy {
            missing: true,
            ..Policy::default()
        },
    ] {
        let error = pool.collect(&mut actor, 1, &mut rows).unwrap_err();
        assert!(matches!(error, PoolError::Inference(_)));
        assert!(rows.iter().all(Vec::is_empty));
        assert!(!error.to_string().is_empty());
    }
    pool.collect(&mut Policy::default(), 16, &mut rows).unwrap();
    let mut expected = Vec::new();
    collect_batch(&mut runners(3), &mut Policy::default(), 16, &mut expected).unwrap();
    assert_eq!(rows, expected);
}

#[test]
fn real_steps_overlap_and_all_failures_are_drained_before_retry() {
    let barrier = Arc::new(Barrier::new(5));
    let mut pool = RunnerPool::new((0..5).map(|i| {
        Runner::new(
            Task {
                barrier: Some(barrier.clone()),
                reset_fails: i == 2,
                step_fails: i == 1 || i == 3,
                ..Task::default()
            },
            i,
        )
    }))
    .unwrap();
    let mut actor = Policy::default();
    let mut rows = Vec::new();
    let reset = pool.collect(&mut actor, 5, &mut rows).unwrap_err();
    assert_eq!(
        reset,
        PoolError::Workers(vec![(
            2,
            WorkerError::Environment(RunError::Reset("reset"))
        )])
    );
    assert_eq!(actor.calls, 0);
    let steps = pool.collect(&mut actor, 5, &mut rows).unwrap_err();
    assert_eq!(
        steps,
        PoolError::Workers(vec![
            (1, WorkerError::Environment(RunError::Step("step"))),
            (3, WorkerError::Environment(RunError::Step("step")))
        ])
    );
    assert_eq!(
        rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [1, 0, 1, 0, 1]
    );
    pool.collect(&mut actor, 3, &mut rows).unwrap();
    assert!(rows[1][0].info.1 && rows[3][0].info.1);
}

#[test]
fn replace_a_dead_worker_without_advancing_healthy_lanes() {
    let mut pool = RunnerPool::new([
        Runner::new(
            Task {
                panic: true,
                ..Task::default()
            },
            19,
        ),
        Runner::new(Task::default(), 4),
    ])
    .unwrap();
    let mut actor = Policy::default();
    let mut rows = Vec::new();
    for expected in [1, 0] {
        let err = pool.collect(&mut actor, 1, &mut rows).unwrap_err();
        assert_eq!(
            err,
            PoolError::Workers(vec![(0, WorkerError::Disconnected)])
        );
        assert_eq!(rows[1].len(), expected);
        assert!(!err.to_string().is_empty());
    }
    pool.replace(0, Runner::new(Task::default(), 91)).unwrap();
    pool.collect(&mut actor, 1, &mut rows).unwrap();
    assert!(rows[0][0].info.1);
    assert_eq!(rows[1][0].info.0, 1);
}
