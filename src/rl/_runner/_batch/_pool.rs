//! One persistent worker per runner. Only observations, actions, and environment results cross threads.

use super::{
    BatchError, BatchInput, BatchPolicy, BatchSample, Decision, Env, Experience, RunError, Runner,
    decide, map_info,
};
use std::convert::Infallible;
use std::io;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

#[cfg(test)]
mod tests;

/// A single lane can fail while the others complete their real steps.
#[derive(Debug, PartialEq, Eq)]
pub enum WorkerError<E> {
    Environment(RunError<E, Infallible>),
    /// The worker exited unexpectedly. Replace this runner before collecting again.
    Disconnected,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PoolError<E, P> {
    /// No environment took an action in this round.
    Inference(BatchError<E, P>),
    /// All faults in a single round, in original lane order.
    Workers(Vec<(usize, WorkerError<E>)>),
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for PoolError<E, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inference(e) => std::fmt::Display::fmt(e, f),
            Self::Workers(v) => write!(f, "collection failed in lanes {v:?}"),
        }
    }
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for PoolError<E, P> {}

enum Command<E: Env> {
    Prepare,
    Cancel(E::Observation),
    Step(BatchInput<E::Observation>, E::Action),
}

enum Reply<E: Env, M> {
    Ready(BatchInput<E::Observation>),
    Done(Experience<E, M>),
    Failed(RunError<E::Error, Infallible>),
}

struct Worker<E: Env, M> {
    send: Sender<Command<E>>,
    receive: Receiver<Reply<E, M>>,
    handle: JoinHandle<Runner<E>>,
}

impl<E: Env, M> Worker<E, M> {
    fn wait(&self) -> Result<Reply<E, M>, WorkerError<E::Error>> {
        match self.receive.recv() {
            Ok(Reply::Failed(e)) => Err(WorkerError::Environment(e)),
            Ok(r) => Ok(r),
            Err(_) => Err(WorkerError::Disconnected),
        }
    }
    fn finish(self) -> thread::Result<Runner<E>> {
        drop(self.send);
        self.handle.join()
    }
}

fn run<E: Env<Observation: Clone>, M>(
    mut runner: Runner<E>,
    index: usize,
    input: Receiver<Command<E>>,
    output: Sender<Reply<E, M>>,
    capture: impl Fn(&E) -> M,
) -> Runner<E> {
    for command in input {
        let result = match command {
            Command::Prepare => match runner.take_observation() {
                Ok(observation) => Reply::Ready(BatchInput {
                    index,
                    observation,
                    first: runner.elapsed == 0,
                    rng: runner.actions.clone(),
                }),
                Err(e) => Reply::Failed(RunError::Reset(e)),
            },
            Command::Cancel(observation) => {
                runner.current = Some(observation);
                continue;
            }
            Command::Step(input, action) => {
                match runner.apply(input.observation, Decision::new(action), input.rng) {
                    Ok(row) => Reply::Done(map_info(row, |()| capture(runner.env()))),
                    Err(e) => Reply::Failed(e),
                }
            }
        };
        if output.send(result).is_err() {
            break;
        }
    }
    runner
}

// Choose the worker at spawn time, including on replacement. Plain workers
// compile with a zero-sized identity callback and the original unit payload.
enum Start<E: Env, M> {
    Plain(fn(usize, Runner<E>) -> io::Result<Worker<E, M>>),
    Capture(fn(&E) -> M),
}

/// A barrier between parallel environment execution and a single batched policy.
/// Persistent lanes let slow simulators, child processes, and network requests run concurrently.
/// The policy and its training metadata stay on the calling thread, so they need no `Send` bound.
/// The caller can take the runners back to inspect or save their exact states.
///
/// Use [`Self::with_capture`] for data available only after an environment
/// step. Dropping the pool joins all workers. Give blocking environments an I/O timeout.
pub struct RunnerPool<E: Env, M = ()> {
    workers: Vec<Worker<E, M>>,
    start: Start<E, M>,
}

impl<E: Env, M> RunnerPool<E, M> {
    pub fn len(&self) -> usize {
        self.workers.len()
    }
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Finish all lanes, preserving original order. Each thread that panicked returns its panic payload.
    pub fn into_runners(mut self) -> Vec<thread::Result<Runner<E>>> {
        self.workers.drain(..).map(Worker::finish).collect()
    }

    fn cancel(&self, inputs: Vec<BatchInput<E::Observation>>) {
        for input in inputs {
            if let Some(lane) = self.workers.get(input.index) {
                drop(lane.send.send(Command::Cancel(input.observation)));
            }
        }
    }
}

impl<E: Env, M> Drop for RunnerPool<E, M> {
    fn drop(&mut self) {
        for worker in self.workers.drain(..) {
            drop(worker.finish());
        }
    }
}

impl<E> RunnerPool<E>
where
    E: Env<
            Observation: Clone + Send + 'static,
            Action: Send + 'static,
            Error: Send + 'static,
            Reward: Send + 'static,
        > + Send
        + 'static,
{
    /// Spawn one worker for each runner. An empty pool is valid.
    ///
    /// # Errors
    ///
    /// Returns the first thread creation error and joins all started workers.
    pub fn new(runners: impl IntoIterator<Item = Runner<E>>) -> io::Result<Self> {
        Self::start(runners, Start::Plain(|i, r| Self::spawn(i, r, |_| ())))
    }

    /// Collect chronological trajectories, clearing the output first. A successful call matches
    /// [`super::collect_batch`] for independently seeded environments.
    ///
    /// # Errors
    ///
    /// An observation or inference failure takes no actions in the failed round. A step failure leaves each successful lane's transition in its own output. All replies are drained before returning. Policy memory belongs to the caller, including recovery after a rejected batch.
    pub fn collect<P>(
        &mut self,
        policy: &mut P,
        horizon: usize,
        out: &mut Vec<Vec<BatchSample<E, P>>>,
    ) -> Result<(), PoolError<E::Error, P::Error>>
    where
        P: BatchPolicy<E::Observation, Action = E::Action>,
    {
        self.collect_with(policy, horizon, out, |info, ()| info)
    }
}

impl<E, M: Send + 'static> RunnerPool<E, M>
where
    E: Env<
            Observation: Clone + Send + 'static,
            Action: Send + 'static,
            Error: Send + 'static,
            Reward: Send + 'static,
        > + Send
        + 'static,
{
    fn spawn(
        index: usize,
        runner: Runner<E>,
        capture: impl Fn(&E) -> M + Send + 'static,
    ) -> io::Result<Worker<E, M>> {
        let (send, input) = mpsc::channel();
        let (output, receive) = mpsc::channel();
        let handle = thread::Builder::new()
            .name(format!("env-{index}"))
            .spawn(move || run(runner, index, input, output, capture))?;
        Ok(Worker {
            send,
            receive,
            handle,
        })
    }

    /// Capture a result on each worker after every successful step, before
    /// the next reset or action. Replacement workers use the same function.
    ///
    /// For example, `|env| env.last().copied()` copies the outcome metadata
    /// of an [`OptionEnv`](crate::rl::options::OptionEnv) before it expires.
    /// Call [`Self::collect_with`] to join it with the policy's label.
    ///
    /// # Errors
    ///
    /// Returns the first thread creation error and joins all started workers.
    pub fn with_capture(
        runners: impl IntoIterator<Item = Runner<E>>,
        capture: fn(&E) -> M,
    ) -> io::Result<Self> {
        Self::start(runners, Start::Capture(capture))
    }

    fn start(runners: impl IntoIterator<Item = Runner<E>>, start: Start<E, M>) -> io::Result<Self> {
        let mut pool = Self {
            workers: Vec::new(),
            start,
        };
        for (i, runner) in runners.into_iter().enumerate() {
            pool.workers.push(Self::worker(&pool.start, i, runner)?);
        }
        Ok(pool)
    }

    fn worker(start: &Start<E, M>, index: usize, runner: Runner<E>) -> io::Result<Worker<E, M>> {
        match start {
            Start::Plain(spawn) => spawn(index, runner),
            Start::Capture(capture) => Self::spawn(index, runner, *capture),
        }
    }

    /// Retire a failed worker and start a replacement in the same lane. Clear any unfinished targets for this lane.
    pub fn replace(&mut self, index: usize, runner: Runner<E>) -> io::Result<()> {
        let worker = self.workers.get_mut(index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "unknown collection lane")
        })?;
        let old = std::mem::replace(worker, Self::worker(&self.start, index, runner)?);
        drop(old.finish());
        Ok(())
    }

    /// Collect trajectories as in [`super::collect_batch_with`]. In each round,
    /// `combine` runs in lane order on the calling thread. It receives the
    /// original policy label and that step's captured result. Only the latter
    /// crosses threads. The label and combined output need no `Send` bound.
    ///
    /// # Errors
    ///
    /// As for [`RunnerPool::collect`]. On a partial round, only successful
    /// workers contribute rows. Both callbacks skip failed and cancelled steps.
    pub fn collect_with<P, I>(
        &mut self,
        policy: &mut P,
        horizon: usize,
        out: &mut Vec<Vec<Experience<E, I>>>,
        mut combine: impl FnMut(P::Info, M) -> I,
    ) -> Result<(), PoolError<E::Error, P::Error>>
    where
        P: BatchPolicy<E::Observation, Action = E::Action>,
    {
        out.resize_with(self.len(), Vec::new);
        for lane in out.iter_mut() {
            lane.clear();
        }
        if self.is_empty() {
            return Ok(());
        }
        let mut inputs = Vec::with_capacity(self.len());
        let mut info = Vec::with_capacity(self.len());
        let mut failures = Vec::new();
        for _ in 0..horizon {
            for worker in &self.workers {
                // A closed channel is reported when collecting the reply.
                drop(worker.send.send(Command::Prepare));
            }
            for (i, worker) in self.workers.iter().enumerate() {
                match worker.wait() {
                    Ok(Reply::Ready(input)) => inputs.push(input),
                    Err(e) => failures.push((i, e)),
                    _ => failures.push((i, WorkerError::Disconnected)),
                }
            }
            if !failures.is_empty() {
                self.cancel(inputs);
                return Err(PoolError::Workers(failures));
            }
            let decisions = match decide::<_, P, E::Error>(&mut inputs, policy, 0..) {
                Ok(d) => d,
                Err(e) => {
                    self.cancel(inputs);
                    return Err(PoolError::Inference(e));
                }
            };
            for ((worker, input), decision) in
                self.workers.iter().zip(inputs.drain(..)).zip(decisions)
            {
                drop(worker.send.send(Command::Step(input, decision.action)));
                info.push(decision.info);
            }
            for (i, ((worker, rows), info)) in self
                .workers
                .iter()
                .zip(out.iter_mut())
                .zip(info.drain(..))
                .enumerate()
            {
                match worker.wait() {
                    Ok(Reply::Done(row)) => {
                        rows.push(map_info(row, |metadata| combine(info, metadata)))
                    }
                    Err(e) => failures.push((i, e)),
                    _ => failures.push((i, WorkerError::Disconnected)),
                }
            }
            if !failures.is_empty() {
                return Err(PoolError::Workers(failures));
            }
        }
        Ok(())
    }
}
