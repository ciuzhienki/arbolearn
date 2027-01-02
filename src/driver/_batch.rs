//! Shared scheduling for rule evaluations and recurrent model inference.

use crate::search::{Error, Request, Status, StepReport, Token};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;

/// One state machine and its evaluator, independent of the payload of a request.
pub(crate) trait Target<E> {
    type Input;
    type Output;
    type Proof;

    fn drained(&self) -> bool;
    fn packet_limit(&self) -> u32;
    fn in_flight(&self) -> u32;

    // Only asynchronous callers share the limit with workers still running.
    // Single and lockstep drivers start a fresh packet after each delivery.
    fn room(&self, requested: u32, outstanding: u32) -> u32 {
        requested
            .max(1)
            .min(self.packet_limit().saturating_sub(outstanding))
    }

    fn step(&mut self, k: u32, requests: &mut Vec<Request<Self::Input>>) -> StepReport;
    fn evaluate(evaluator: &mut E, batch: &[&Self::Input], out: &mut Vec<Self::Output>);
    fn take_proof(_evaluator: &mut E, _index: usize) -> Option<Self::Proof> {
        None
    }

    fn combine_root(&self, count: usize) -> bool;
    fn finish_batch(&mut self);

    fn accept(
        &mut self,
        request: &Request<Self::Input>,
        result: &Self::Output,
        proof: Option<&Self::Proof>,
        together: bool,
    ) -> Result<(), Error>;

    /// Retires any evaluator state that the driver could not install after a protocol error.
    fn discard(&mut self, _result: Self::Output) {}
}

/// Commit the accepted prefix even if a later row fails validation or unwinds.
struct Delivery<'a, T> {
    search: &'a mut T,
    finish: Option<fn(&mut T)>,
}

impl<T> Drop for Delivery<'_, T> {
    fn drop(&mut self) {
        if let Some(finish) = self.finish {
            finish(self.search);
        }
    }
}

/// A worker owns its request buffer. Lockstep can instead borrow consecutive chunks of a round.
struct Job<I, O, P> {
    requests: Vec<Request<I>>,
    replies: Replies<O, P>,
}

impl<I, O, P> Default for Job<I, O, P> {
    fn default() -> Self {
        Self {
            requests: Vec::new(),
            replies: Replies::default(),
        }
    }
}

struct Replies<O, P> {
    evaluated: Vec<O>,
    /// Empty for evaluators without proofs, including every learned model.
    proofs: Vec<Option<P>>,
}

// A fresh planner may need the owning tree's still-live request path.
// Keep the evaluator's output buffer under the normal retirement guard.
pub(crate) type Adjust<'a, T, O> = dyn Fn(&T, Token, &mut O) + 'a;

impl<O, P> Default for Replies<O, P> {
    fn default() -> Self {
        Self {
            evaluated: Vec::new(),
            proofs: Vec::new(),
        }
    }
}

impl<O, P> Replies<O, P> {
    fn evaluate<T, E>(&mut self, evaluator: &mut E, requests: &[Request<T::Input>])
    where
        T: Target<E, Output = O, Proof = P>,
    {
        self.evaluated.clear();
        self.proofs.clear();
        if let [one] = requests {
            T::evaluate(evaluator, &[&one.state], &mut self.evaluated);
        } else {
            let inputs: Vec<_> = requests.iter().map(|r| &r.state).collect();
            T::evaluate(evaluator, &inputs, &mut self.evaluated);
        }
        // Resolve rejects malformed batches and retires any model handles they produced.
        if self.evaluated.len() != requests.len() {
            return;
        }
        for i in 0..self.evaluated.len() {
            if let Some(proof) = T::take_proof(evaluator, i) {
                self.proofs.resize_with(i, || None);
                self.proofs.push(Some(proof));
            }
        }
    }

    /// A single search needs no index vector. The first participating tree owns any surplus.
    fn owner(owners: &[usize], i: usize) -> usize {
        owners
            .get(i)
            .or_else(|| owners.first())
            .copied()
            .unwrap_or(0)
    }

    fn discard_from<T: Target<E, Output = O, Proof = P>, E>(
        &mut self,
        searches: &mut [T],
        owners: &[usize],
        start: usize,
    ) {
        for (offset, result) in self.evaluated.drain(start..).enumerate() {
            if let Some(search) = searches.get_mut(Self::owner(owners, start + offset)) {
                search.discard(result);
            }
        }
    }

    fn process<T: Target<E, Output = O, Proof = P>, E>(
        &mut self,
        searches: &mut [T],
        evaluator: &mut E,
        requests: &[Request<T::Input>],
        owners: &[usize],
        adjust: Option<&Adjust<'_, T, O>>,
    ) -> Result<(), Error> {
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
            self.evaluate::<T, E>(evaluator, requests);
            if let Some(adjust) = adjust
                && requests.len() == self.evaluated.len()
            {
                for (i, (request, row)) in requests.iter().zip(&mut self.evaluated).enumerate() {
                    if let Some(tree) = searches.get(Self::owner(owners, i)) {
                        adjust(tree, request.token, row);
                    }
                }
            }
        })) {
            // Even a complete output buffer is untrusted if the callback did not return.
            self.discard_from(searches, owners, 0);
            resume_unwind(payload);
        }
        self.resolve(searches, requests, owners)
    }

    fn resolve<T: Target<E, Output = O, Proof = P>, E>(
        &mut self,
        searches: &mut [T],
        requests: &[Request<T::Input>],
        owners: &[usize],
    ) -> Result<(), Error> {
        if self.evaluated.len() != requests.len() {
            self.discard_from(searches, owners, 0);
            return Err(Error::EvaluationCount);
        }
        // Lockstep appends each tree's requests in a run. A worker job has only one owner.
        debug_assert!(owners.is_empty() || owners.len() == requests.len());
        let single = owners.is_empty().then_some((0, requests.len()));
        let groups = owners
            .chunk_by(|a, b| a == b)
            .filter_map(|run| Some((*run.first()?, run.len())));
        let mut rows = requests.iter().zip(&self.evaluated).enumerate();
        for (owner, count) in groups.chain(single) {
            let search = searches.get_mut(owner).ok_or(Error::EvaluationCount)?;
            let together = self.proofs.is_empty() && search.combine_root(count);
            let mut delivery = Delivery {
                search,
                finish: None,
            };
            for (i, (request, result)) in rows.by_ref().take(count) {
                let proof = self.proofs.get(i).and_then(Option::as_ref);
                if let Err(error) = delivery.search.accept(request, result, proof, together) {
                    drop(delivery);
                    self.discard_from(searches, owners, i);
                    return Err(error);
                }
                if together {
                    delivery.finish = Some(T::finish_batch);
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn lockstep<T: Target<E>, E>(
    searches: &mut [T],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    mut stop: impl FnMut() -> bool,
) -> Result<(), Error> {
    schedule(
        searches,
        evaluator,
        |s| s.room(k, 0),
        max_rows,
        |_, active| {
            if stop() {
                active.clear();
            }
        },
        None,
    )
}

pub(crate) fn lockstep_until<T: Target<E>, E>(
    searches: &mut [T],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    mut pause: impl FnMut(usize, &T) -> bool,
) -> Result<(), Error> {
    schedule(
        searches,
        evaluator,
        |s| s.room(k, 0),
        max_rows,
        |trees, active| {
            active.retain(|&i| trees.get(i).is_some_and(|tree| !pause(i, tree)));
        },
        None,
    )
}

pub(crate) fn schedule<T: Target<E>, E>(
    searches: &mut [T],
    evaluator: &mut E,
    packet: impl Fn(&T) -> u32,
    max_rows: usize,
    mut prepare: impl FnMut(&[T], &mut Vec<usize>),
    adjust: Option<&Adjust<'_, T, T::Output>>,
) -> Result<(), Error> {
    if !searches.iter().all(Target::drained) {
        return Err(Error::NotDrained);
    }
    let limit = max_rows.max(1);
    let mut active: Vec<_> = (0..searches.len()).collect();
    let mut requests = Vec::new();
    let mut owners = Vec::new();
    let mut replies = Replies::default();
    while !active.is_empty() {
        // Check every tree before routing so a callback panic leaves the entire round drained.
        prepare(searches, &mut active);
        // Keep live trees in their input order. Most rounds finish no tree and rewrite no index.
        let mut live = 0;
        for turn in 0..active.len() {
            let Some(&index) = active.get(turn) else {
                break;
            };
            let Some(search) = searches.get_mut(index) else {
                continue;
            };
            let report = search.step(packet(search), &mut requests);
            owners.resize(requests.len(), index);
            if !matches!(report.status, Status::Finished(_)) {
                if live != turn {
                    active.swap(live, turn);
                }
                live += 1;
            }
            // A packet can cross several batch boundaries. Only its last, partial batch carries over.
            if requests.len() >= limit {
                let full = requests.len() / limit;
                for (batch, ids) in requests.chunks_exact(limit).zip(owners.chunks_exact(limit)) {
                    replies.process(searches, evaluator, batch, ids, adjust)?;
                }
                requests.drain(..full * limit);
                owners.drain(..full * limit);
            }
        }
        active.truncate(live);
        // In unbounded lockstep this is the entire round.
        if !requests.is_empty() {
            replies.process(searches, evaluator, &requests, &owners, adjust)?;
            requests.clear();
            owners.clear();
        }
    }
    Ok(())
}

/// Routes up to `room` visits, trying the unplaced remainder again until a step places nothing. Returns whether the search finished.
fn fill<T: Target<E>, E>(
    search: &mut T,
    mut room: u32,
    requests: &mut Vec<Request<T::Input>>,
) -> bool {
    requests.clear();
    while room > 0 {
        let report = search.step(room, requests);
        room = room.saturating_sub(report.placed);
        if matches!(report.status, Status::Finished(_)) {
            return true;
        }
        if report.placed == 0 || report.status != Status::Running {
            break;
        }
    }
    false
}

pub(crate) fn single<T: Target<E>, E>(
    search: &mut T,
    evaluator: &mut E,
    k: u32,
    mut stop: impl FnMut(&T) -> bool,
) -> Result<(), Error> {
    if !search.drained() {
        return Err(Error::NotDrained);
    }
    let mut job = Job::default();
    while !stop(search) {
        let room = search.room(k, 0);
        let finished = fill(search, room, &mut job.requests);
        if !job.requests.is_empty() {
            job.replies.process(
                std::slice::from_mut(search),
                evaluator,
                &job.requests,
                &[],
                None,
            )?;
        } else if finished {
            break;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum Order {
    Submitted,
    Ready,
}

pub(crate) fn threaded<T, E>(
    search: &mut T,
    evaluators: &mut [E],
    k: u32,
    order: Order,
    mut stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    T: Target<E>,
    T::Input: Send,
    T::Output: Send,
    T::Proof: Send,
    E: Send,
{
    if !search.drained() {
        return Err(Error::NotDrained);
    }
    if evaluators.is_empty() {
        return Err(Error::EvaluationCount);
    }
    std::thread::scope(|scope| {
        // A private mailbox per worker preserves submission order. A shared mailbox allows the first result to run ahead.
        let (shared_tx, shared_rx) = mpsc::channel();
        let mut workers = Vec::with_capacity(evaluators.len());
        for (index, evaluator) in evaluators.iter_mut().enumerate() {
            let (job_tx, job_rx) = mpsc::channel::<Job<T::Input, T::Output, T::Proof>>();
            let (done_tx, done_rx) = match order {
                Order::Ready => (shared_tx.clone(), None),
                Order::Submitted => {
                    let (tx, rx) = mpsc::channel();
                    (tx, Some(rx))
                }
            };
            scope.spawn(move || {
                while let Ok(mut job) = job_rx.recv() {
                    // A panic must wake a shared receiver even while other senders remain alive.
                    // Return partial predictions for handle retirement, then exit this worker.
                    let status = catch_unwind(AssertUnwindSafe(|| {
                        job.replies.evaluate::<T, E>(evaluator, &job.requests);
                    }));
                    let failed = status.is_err();
                    if done_tx.send((index, job, status)).is_err() || failed {
                        return;
                    }
                }
            });
            workers.push((job_tx, done_rx));
        }
        drop(shared_tx);
        let mut free: VecDeque<usize> = (0..workers.len()).collect();
        let mut ordered = VecDeque::new();
        let mut spare: Vec<Job<T::Input, T::Output, T::Proof>> = Vec::new();
        let mut stopping = false;
        let mut result = Ok(());
        let mut panic = None;
        loop {
            if !stopping {
                match catch_unwind(AssertUnwindSafe(&mut stop)) {
                    Ok(done) => stopping = done,
                    Err(payload) => {
                        // Outstanding evaluators still own their output buffers. Collect them before unwinding the caller.
                        panic = Some(payload);
                        stopping = true;
                    }
                }
            }
            let mut finished = false;
            while !stopping && let Some(&worker) = free.front() {
                let room = search.room(k, search.in_flight());
                if room == 0 {
                    break;
                }
                let mut job = spare.pop().unwrap_or_default();
                finished = fill(search, room, &mut job.requests);
                if job.requests.is_empty() {
                    spare.push(job);
                    break;
                }
                let (tx, rx) = workers.get(worker).ok_or(Error::EvaluationCount)?;
                tx.send(job).map_err(|_| Error::EvaluationCount)?;
                free.pop_front();
                if let Some(receiver) = rx {
                    ordered.push_back(receiver);
                }
            }
            if free.len() == workers.len() {
                if finished || stopping {
                    if let Some(payload) = panic {
                        resume_unwind(payload);
                    }
                    return result;
                }
                // The last packet placed only visits that need no evaluation.
                continue;
            }
            let mailbox = ordered.pop_front().unwrap_or(&shared_rx);
            let (worker, mut job, status) = mailbox.recv().map_err(|_| Error::EvaluationCount)?;
            if let Err(payload) = status {
                panic.get_or_insert(payload);
            }
            if result.is_ok() && panic.is_none() {
                result = job
                    .replies
                    .resolve(std::slice::from_mut(search), &job.requests, &[]);
            } else {
                // Drain later batches without installing any more predictions after the first failure.
                job.replies
                    .discard_from(std::slice::from_mut(search), &[], 0);
            }
            stopping |= result.is_err() || panic.is_some();
            spare.push(job);
            free.push_back(worker);
        }
    })
}
