//! Share the CPU scheduler across tree search and root calculations. The caller always participates.

use std::thread;

/// Maximum CPU workers available to a call with this upper bound,
/// including the caller. Query this before choosing between serial and
/// parallel algorithms. No threads start here. A zero request returns
/// zero and remains invalid for search.
///
/// With the `pool` feature this shares the calling thread's cached CPU
/// count with the scheduler. Call `release_workers` after changing affinity.
#[must_use]
pub fn cpu_worker_limit(requested: usize) -> usize {
    if requested <= 1 {
        return requested;
    }
    #[cfg(feature = "pool")]
    if let Some(limit) = cache::limit(requested) {
        return limit;
    }
    thread::available_parallelism().map_or(1, |n| requested.min(n.get()))
}

pub(crate) struct Workers {
    pub limit: usize,
    #[cfg(feature = "pool")]
    pub(crate) pool: Option<std::rc::Rc<rayon_core::ThreadPool>>,
}

impl Workers {
    pub fn new(requested: usize) -> Self {
        debug_assert!(requested > 0);
        if requested == 1 {
            return Self {
                limit: 1,
                #[cfg(feature = "pool")]
                pool: None,
            };
        }
        #[cfg(feature = "pool")]
        if let Some(workers) = cache::acquire(requested) {
            return workers;
        }
        Self {
            limit: cpu_worker_limit(requested),
            #[cfg(feature = "pool")]
            pool: None,
        }
    }

    /// The jobs own disjoint output slots. Keep results in input order even if expensive trees finish last.
    pub fn each<T: Send>(
        &self,
        jobs: impl ExactSizeIterator<Item = T> + Send,
        run: impl Fn(T) + Sync,
    ) {
        let count = self.limit.min(jobs.len());
        if count <= 1 {
            jobs.for_each(run);
            return;
        }
        let queue = std::sync::Mutex::new(jobs);
        let work = || {
            loop {
                let job = queue
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .next();
                let Some(job) = job else { break };
                run(job);
            }
        };
        #[cfg(feature = "pool")]
        if let Some(pool) = self.pool.as_ref() {
            pool.in_place_scope(|scope| {
                for _ in 1..count {
                    scope.spawn(|_| work());
                }
                work();
            });
            return;
        }
        thread::scope(|scope| {
            for _ in 1..count {
                // The caller can drain the queue if the OS declines another thread.
                if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
    }
}

/// Release idle CPU workers belonging to the calling thread. The next parallel call checks the available CPU count again. Use after changing CPU affinity, or between separate training jobs. Workers also retire when their caller exits.
#[cfg(feature = "pool")]
pub fn release_workers() {
    cache::clear();
}

#[cfg(feature = "pool")]
mod cache {
    use super::Workers;
    use rayon_core::{ThreadPool, ThreadPoolBuilder};
    use std::{cell::RefCell, process, rc::Rc, thread};

    struct Local {
        pid: u32,
        available: usize,
        pool: Option<Rc<ThreadPool>>,
    }

    thread_local! {
        static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
    }

    fn check_process(local: &mut Option<Local>) {
        // An inherited pool has no live worker threads after fork. Never call into its allocator or locks in the child.
        if local.as_ref().is_some_and(|p| p.pid != process::id()) {
            std::mem::forget(local.take());
        }
    }

    pub(super) fn clear() {
        let _ = LOCAL.try_with(|cell| {
            let mut local = cell.borrow_mut();
            check_process(&mut local);
            *local = None;
        });
    }

    fn with_cache<T>(run: impl FnOnce(&mut Local) -> T) -> Option<T> {
        LOCAL
            .try_with(|cell| {
                let mut local = cell.borrow_mut();
                check_process(&mut local);
                let cache = local.get_or_insert_with(|| Local {
                    pid: process::id(),
                    available: thread::available_parallelism().map_or(1, usize::from),
                    pool: None,
                });
                run(cache)
            })
            .ok()
    }

    pub(super) fn limit(requested: usize) -> Option<usize> {
        with_cache(|cache| requested.min(cache.available))
    }

    pub(super) fn acquire(requested: usize) -> Option<Workers> {
        with_cache(|cache| {
            let limit = requested.min(cache.available);
            if limit > 1
                && cache
                    .pool
                    .as_ref()
                    .is_none_or(|p| p.current_num_threads() < limit - 1)
            {
                // Only replace a smaller pool on success. Otherwise fall back to scoped threads for this call.
                let pool = ThreadPoolBuilder::new()
                    .num_threads(limit - 1)
                    .thread_name(|i| format!("arbolearn-{i}"))
                    .build()
                    .ok()?;
                cache.pool = Some(Rc::new(pool));
            }
            Some(Workers {
                limit,
                pool: cache.pool.clone(),
            })
        })
        .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::Workers;

    #[test]
    fn dispatch_and_execution_share_one_cpu_limit() {
        assert_eq!(super::cpu_worker_limit(0), 0);
        for requested in [1, 3, 2, 4] {
            let expected = super::cpu_worker_limit(requested);
            let actual = Workers::new(requested);
            assert_eq!(actual.limit, expected);
        }
    }

    #[test]
    fn all_slots_have_exactly_one_owner_even_with_empty_batches_and_excess_workers() {
        for size in [0, 1, 3, 1229] {
            for requested in [1, 4, 2] {
                let workers = Workers::new(requested);
                assert!((1..=requested).contains(&workers.limit));
                let mut dst = vec![0; size];
                workers.each(dst.iter_mut().enumerate(), |(i, x)| *x += i + 1);
                assert!(dst.into_iter().eq(1..=size));
            }
        }
    }

    #[cfg(feature = "pool")]
    #[test]
    fn one_cache_per_caller_grows_shares_and_releases() {
        use std::rc::Rc;
        let first = Workers::new(3);
        let Some(initial) = first.pool else { return };
        let second = Workers::new(2).pool.unwrap();
        assert!(Rc::ptr_eq(&initial, &second));
        assert!(Workers::new(1).pool.is_none());
        super::release_workers();
        let next = Workers::new(2).pool.unwrap();
        assert!(!Rc::ptr_eq(&initial, &next));
        super::release_workers();
    }
}
