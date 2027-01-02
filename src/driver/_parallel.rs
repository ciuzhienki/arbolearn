//! Run disjoint groups of searches in parallel. The queue never owns a running tree.

use super::_batch::{Target, lockstep};
use crate::search::Error;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

// This also covers failure to launch a thread after others have started with open budgets.
// Signal before the scope waits for them, even if user code unwinds.
fn watch(stopped: &AtomicBool, job: impl FnOnce() -> Result<(), Error>) -> Result<(), Error> {
    let result = catch_unwind(AssertUnwindSafe(job));
    if !matches!(result, Ok(Ok(()))) {
        stopped.store(true, Ordering::Relaxed);
    }
    result.unwrap_or_else(|panic| resume_unwind(panic))
}

fn poll_stop(stopped: &AtomicBool, stop: impl FnOnce() -> bool) -> bool {
    if stopped.load(Ordering::Relaxed) {
        return true;
    }
    if stop() {
        stopped.store(true, Ordering::Relaxed);
        return true;
    }
    // A peer can publish a stop while user code is running. Admit a
    // round only at this final check. An admitted round still drains.
    stopped.load(Ordering::Relaxed)
}

pub(crate) fn run<T, E>(
    searches: &mut [T],
    evaluators: &mut [E],
    k: u32,
    group_size: usize,
    stop: impl Fn() -> bool + Sync,
) -> Result<(), Error>
where
    T: Target<E> + Send,
    E: Send,
{
    if searches.is_empty() {
        return Ok(());
    }
    if !searches.iter().all(Target::drained) {
        return Err(Error::NotDrained);
    }
    let Some((first, others)) = evaluators.split_first_mut() else {
        return Err(Error::EvaluationCount);
    };
    let groups = searches.chunks_mut(group_size.max(1));
    let extra = others.len().min(groups.len() - 1);
    let queue = Mutex::new(groups);
    // Only the flag crosses thread boundaries during work. Joining publishes every tree and evaluator.
    let stopped = AtomicBool::new(false);
    let should_stop = || poll_stop(&stopped, &stop);

    let work = |evaluator: &mut E| {
        while !stopped.load(Ordering::Relaxed) {
            // Release the lock before routing or calling user code.
            let group = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some(group) = group else { break };
            lockstep(group, evaluator, k, usize::MAX, should_stop)?;
        }
        Ok(())
    };

    if extra == 0 {
        return work(first);
    }
    let stopped = &stopped;
    thread::scope(|scope| {
        watch(stopped, || {
            let workers: Vec<_> = others
                .iter_mut()
                .take(extra)
                .map(|evaluator| scope.spawn(move || watch(stopped, || work(evaluator))))
                .collect();
            work(first)?;
            let mut status = Ok(());
            for worker in workers {
                let other = worker.join().unwrap_or_else(|panic| resume_unwind(panic));
                status = status.and(other);
            }
            status
        })
    })
}

#[test]
fn a_single_stop_published_during_a_false_poll_prevents_dispatch() {
    use crate::_testing::{Uniform, othello::Othello};
    use crate::search::{Config, Search, Spec};

    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(1)).unwrap();
    let stopped = AtomicBool::new(false);
    let mut calls = 0;
    lockstep(
        std::slice::from_mut(&mut search),
        &mut Uniform,
        1,
        usize::MAX,
        || {
            poll_stop(&stopped, || {
                calls += 1;
                assert_eq!(calls, 1, "the stop signal must survive its first poll");
                // Joining puts the peer's single true result and its
                // publication before this callback returns false.
                thread::scope(|scope| {
                    let peer = scope.spawn(|| poll_stop(&stopped, || true));
                    assert!(peer.join().unwrap());
                });
                false
            })
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert!(search.drained());
    assert!(search.outcome().evaluation().is_none());
    assert!(poll_stop(&stopped, || panic!("polled after a stop")));
}
