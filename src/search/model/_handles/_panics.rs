//! Follow the handles across unwinding, including incomplete batches and stopped workers.

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
fn a_worker_panic_propagates_after_retiring_partial_replies() {
    struct Fails(usize);
    impl Evaluator<usize, u8, ZeroSum> for Fails {
        fn evaluate(
            &mut self,
            _: &[&Input<usize, u8>],
            out: &mut Vec<Transition<usize, u8, ZeroSum>>,
        ) {
            out.push(Transition {
                child: decision(self.0),
                reward: ZeroSum(0.),
                discount: 1.,
            });
            panic!("partial prediction");
        }
    }
    for ready in [false, true] {
        let mut search = started();
        let mut workers = [Fails(1), Fails(2)];
        let result = catch_unwind(AssertUnwindSafe(|| {
            if ready {
                threaded_ready(&mut search, &mut workers, 2, || false)
            } else {
                threaded(&mut search, &mut workers, 2, || false)
            }
        }));
        assert!(result.is_err());
        let mut unused = search.take_released();
        unused.sort_unstable();
        assert_eq!(unused, [1, 2]);
        search.cancel();
        assert_eq!(search.into_handles(), [0]);
    }
}

/// Returns every row (even a surplus one) before failing. Length alone cannot signal success.
struct Interrupted {
    calls: usize,
    fail: usize,
    next: usize,
}

impl Evaluator<usize, u8, ZeroSum> for Interrupted {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, u8>],
        out: &mut Vec<Transition<usize, u8, ZeroSum>>,
    ) {
        self.calls += 1;
        let mut model = Fault {
            next: self.next,
            invalid: None,
            extra: self.fail > 1 && self.calls == self.fail,
        };
        model.evaluate(batch, out);
        self.next = model.next;
        if self.calls == self.fail {
            panic!("evaluation interrupted");
        }
    }
}

#[test]
fn an_interrupted_batch_returns_handles_to_each_owner() {
    for (n, limit, fail) in [(1, 0, 1), (3, 0, 1), (3, 3, 2)] {
        let mut searches: Vec<_> = (0..n).map(|_| started()).collect();
        let mut model = Interrupted {
            calls: 0,
            fail,
            next: 1,
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            if n == 1 {
                single(&mut searches[0], &mut model, 2, || false)
            } else if limit == 0 {
                lockstep(&mut searches, &mut model, 2, || false)
            } else {
                lockstep_bounded(&mut searches, &mut model, 2, limit, || false)
            }
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"evaluation interrupted")
        );
        for (i, mut search) in searches.into_iter().enumerate() {
            let (installed, retired) = if fail == 1 {
                (vec![0], vec![2 * i + 1, 2 * i + 2])
            } else {
                // The first three predictions were installed before the second batch failed. The surplus belongs to that batch's first tree.
                [
                    (vec![0, 1, 2], vec![]),
                    (vec![0, 3], vec![4, 7]),
                    (vec![0], vec![5, 6]),
                ][i]
                    .clone()
            };
            assert_eq!(search.take_released(), retired);
            search.cancel();
            assert_eq!(search.into_handles(), installed);
        }
    }
}

#[test]
fn a_stop_callback_panic_retires_the_outstanding_batch() {
    for ready in [false, true] {
        let mut search = started();
        let mut workers = [1, 3].map(|next| Fault {
            next,
            invalid: None,
            extra: false,
        });
        let mut polls = 0;
        let mut stop = || {
            polls += 1;
            assert!(polls < 2, "stop interrupted");
            false
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            if ready {
                threaded_ready(&mut search, &mut workers, 2, &mut stop)
            } else {
                threaded(&mut search, &mut workers, 2, &mut stop)
            }
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"stop interrupted")
        );
        let mut handles = search.take_released();
        assert_eq!(handles.len(), 2);
        assert_eq!(search.outcome().visits().0, 2);
        search.cancel();
        handles.extend(search.into_handles());
        handles.sort_unstable();
        assert_eq!(handles, [0, 1, 2, 3, 4]);
    }
}
