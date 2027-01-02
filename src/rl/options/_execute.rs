//! The same lane state machine drives interaction and batched simulation.

use super::{
    Call, Command, Controller, Discrete, End, Error, Info, Input, Invalid, Options, Outcome,
    Request, Segment, Step, Stop, Utility, Work, returns,
};
use crate::rng::{Rng, mix64};
use crate::utility::Continuation;
use std::num::NonZeroUsize;

mod _environment;
pub use _environment::OptionEnv;

type Row<S, A, R> = Step<Discrete<S, A>, R>;
type Scored<S, A, R> = (Row<S, A, R>, Continuation<R>);
type Simulated<S, A, R> = Outcome<Discrete<S, A>, R>;
type ScoredOutcome<S, A, R> = (Simulated<S, A, R>, Continuation<R>);
type Reply<T, D, P> = Result<T, Error<D, P>>;

// For a primitive transition the immediate reward is also its task score.
fn primitive_row<S, A, R: Utility>(row: Row<S, A, R>) -> Scored<S, A, R> {
    let raw = Continuation::new(row.reward);
    (row, raw)
}

// A batch can start with one lane or shrink to one. Keep its original index even when only one row remains.
fn single_step<S, A, T, D, P>(
    lane: usize,
    observation: &Discrete<S, A>,
    action: &A,
    rows: &mut Vec<T>,
    step: &mut impl FnMut(&[Request<'_, S, A>], &mut Vec<T>) -> Result<(), D>,
) -> Reply<T, D, P> {
    let request = Request {
        lane,
        observation,
        action,
    };
    step(&[request], rows).map_err(Error::Dynamics)?;
    if rows.len() != 1 {
        return Err(Error::Count);
    }
    rows.pop().ok_or(Error::Count)
}

struct Lane<S, A, R> {
    input: Input<S, A>,
    seeds: Rng,
    path: Segment<R>,
    end: End,
    stop: Option<Stop>,
    primitive: bool,
    command: Option<A>,
}

impl<S, A: Eq, R: Utility> Lane<S, A, R> {
    fn new<C>(mut input: Input<S, A>, options: &Options<C>, primitive: bool) -> Self {
        input.limit = input.duration_limit(options.limit, primitive);
        // A fixed seed must identify distinct streams at every depth, including the unchanged root. Shift by the difference from the depth-zero key.
        let seed = if options.depth == 0 {
            input.seed
        } else {
            const NEST: u64 = u64::from_be_bytes(*b"opt.nest");
            let shift = mix64(NEST.wrapping_add(options.depth)).wrapping_sub(mix64(NEST));
            input.seed.wrapping_add(shift)
        };
        Self {
            seeds: Rng::new(seed),
            command: None,
            input,
            primitive,
            path: Segment::new(options.gamma),
            end: End::Continuing,
            stop: None,
        }
    }

    // A primitive is already owned by the input. Only a controller needs a separate action slot.
    fn pending(&self) -> Option<&A> {
        if self.primitive {
            self.stop.is_none().then_some(&self.input.action)
        } else {
            self.command.as_ref()
        }
    }

    fn call(&mut self, lane: usize) -> Option<Call<'_, S, A>> {
        if self.primitive || self.stop.is_some() {
            return None;
        }
        Some(Call {
            lane,
            elapsed: self.path.steps,
            observation: &self.input.observation,
            option: &self.input.action,
            seed: self.seeds.next_u64(),
        })
    }

    fn apply<D, P>(
        &mut self,
        lane: usize,
        command: Command<A>,
        interrupted: bool,
    ) -> Result<(), Error<D, P>> {
        match command {
            Command::Act(a) => {
                if !self.input.observation.actions.contains(&a) {
                    return Err(Error::Unavailable { lane });
                }
                if interrupted && self.path.steps > 0 {
                    self.stop = Some(Stop::Interrupted);
                } else {
                    self.command = Some(a);
                }
            }
            Command::Finish | Command::Interrupt => {
                if self.path.steps == 0 {
                    return Err(Error::Empty { lane });
                }
                self.stop = Some(if matches!(command, Command::Finish) {
                    Stop::Finished
                } else {
                    Stop::Interrupted
                });
            }
        }
        Ok(())
    }

    fn advance(
        &mut self,
        (mut row, score): Scored<S, A, R>,
        interrupted: bool,
    ) -> Result<(), returns::Error> {
        if !row.end.done()
            && self
                .input
                .remaining
                .is_some_and(|n| self.path.steps == n.get() - 1)
        {
            row.end = End::Truncated;
        }
        self.path.push(&row, score)?;
        self.input.observation = row.observation;
        self.end = row.end;
        self.command = None;
        self.stop = if row.end.done() {
            Some(Stop::Boundary)
        } else if self.primitive {
            Some(Stop::Primitive)
        } else if interrupted {
            Some(Stop::Interrupted)
        } else if self.path.steps == self.input.limit.get() {
            Some(Stop::Limit)
        } else {
            None
        };
        Ok(())
    }

    fn finish<D, P>(self, lane: usize) -> Reply<ScoredOutcome<S, A, R>, D, P> {
        let duration = NonZeroUsize::new(self.path.steps).ok_or(Error::Empty { lane })?;
        let stop = self.stop.ok_or(Error::Count)?;
        let score = self.path.raw;
        let outcome = Outcome {
            info: Info {
                duration,
                stop,
                reward_sum: score.value(),
            },
            next: self.path.finish(self.input.observation, self.end),
        };
        Ok((outcome, score))
    }
}

impl<C> Options<C> {
    // Check before taking ownership of the observation or advancing any stream. Once admitted, even a concurrent interrupt yields a nonempty prefix.
    fn admit<S, A: Eq, D>(
        &self,
        lane: usize,
        observation: &Discrete<S, A>,
        action: &A,
        ids: &mut Vec<A>,
    ) -> Result<bool, Error<D, C::Error>>
    where
        C: Controller<S, A>,
    {
        if observation.actions.contains(action) {
            return Ok(true);
        }
        if self.depth == 0 && self.interrupted() {
            return Err(Error::Cancelled);
        }
        // Simulation can bypass menu(). Check the selected ID in one pass without rebuilding or validating the entire augmented menu.
        let mut matches = self.offers(observation, ids).filter(|id| id == action);
        if matches.next().is_none() {
            return Err(Error::Unavailable { lane });
        }
        if matches.next().is_some() {
            return Err(Error::Menu(Invalid::Collision));
        }
        Ok(false)
    }

    /// Execute one decision. Each primitive reward also counts toward the task score. See [`Self::run_batch`] for the batched form or [`Self::run_scored`] for nested decisions.
    ///
    /// # Errors
    ///
    /// Rejects unavailable actions, duplicate offers of the selected option, empty options, malformed replies, and invalid numerical data. Forwards simulator and controller errors.
    pub fn run<S, A: Eq, R: Utility, D>(
        &mut self,
        input: Input<S, A>,
        mut step: impl FnMut(&Discrete<S, A>, &A) -> Result<Row<S, A, R>, D>,
    ) -> Reply<Simulated<S, A, R>, D, C::Error>
    where
        C: Controller<S, A>,
    {
        self.run_scored(input, |s, a| step(s, a).map(primitive_row))
            .map(|(outcome, _)| outcome)
    }

    /// Execute one decision with a separate undiscounted score for each dynamics reply.
    ///
    /// Return the inner [`Step`] and its score as a [`Continuation`]. For a single primitive use `Continuation::new(step.reward)`. For nested simulation forward the inner
    /// `(outcome.next, score)`, restoring its menu when needed. Use the same gamma at every level and leave the inner step's discount unchanged. Create an inner executor with [`Self::nested`] to carry the caller's admission through a shared interruption.
    ///
    /// The result pairs the usual [`Outcome`] with the accumulated score, including its rounding correction. [`Info::reward_sum`] is its rounded value. Duration, limits and [`Work`] count calls at this level. Count inner work separately.
    ///
    /// # Errors
    ///
    /// As for [`Self::run`]. The accumulated score must also remain finite.
    pub fn run_scored<S, A: Eq, R: Utility, D>(
        &mut self,
        input: Input<S, A>,
        mut step: impl FnMut(&Discrete<S, A>, &A) -> Result<Scored<S, A, R>, D>,
    ) -> Reply<ScoredOutcome<S, A, R>, D, C::Error>
    where
        C: Controller<S, A>,
    {
        let primitive = self.admit(0, &input.observation, &input.action, &mut Vec::new())?;
        self.execute(Lane::new(input, self, primitive), |s, a| {
            step(s, a).map_err(Error::Dynamics)
        })?
        .finish(0)
    }

    fn execute<S, A: Eq, R: Utility, D>(
        &mut self,
        mut lane: Lane<S, A, R>,
        step: impl FnMut(&Discrete<S, A>, &A) -> Result<Scored<S, A, R>, Error<D, C::Error>>,
    ) -> Result<Lane<S, A, R>, Error<D, C::Error>>
    where
        C: Controller<S, A>,
    {
        self.work.decisions = self.work.decisions.saturating_add(1);
        self.execute_lane(0, &mut lane, &mut Vec::new(), step)?;
        Ok(lane)
    }

    fn execute_lane<S, A: Eq, R: Utility, D>(
        &mut self,
        index: usize,
        lane: &mut Lane<S, A, R>,
        commands: &mut Vec<Command<A>>,
        mut step: impl FnMut(&Discrete<S, A>, &A) -> Result<Scored<S, A, R>, Error<D, C::Error>>,
    ) -> Result<(), Error<D, C::Error>>
    where
        C: Controller<S, A>,
    {
        loop {
            let mut interrupted = false;
            if let Some(call) = lane.call(index) {
                interrupted = self.select(std::slice::from_ref(&call), commands)?;
                lane.apply(index, commands.pop().ok_or(Error::Count)?, interrupted)?;
            }
            let Some(action) = lane.pending() else { break };
            self.work.dynamics(1);
            let row = step(&lane.input.observation, action)?;
            lane.advance(row, interrupted || self.interrupted())
                .map_err(Error::Return)?;
            if lane.stop.is_some() {
                break;
            }
        }
        Ok(())
    }

    /// Execute independent primitive and option choices. Only active lanes enter inference and dynamics. Append one step per request to the empty output buffer in request order. Use the original `lane` to index stateful simulators or dynamics random streams. Outcomes retain input order, even when durations differ. For nested simulation see [`Self::run_batch_scored`].
    ///
    /// # Errors
    ///
    /// Admission is atomic across the batch. At an independent decision, a pending interrupt rejects a batch containing an option before any lane moves. A primitive-only batch and calls already dispatched to a [nested executor](Self::nested) can still run. As for [`Self::run`], errors after admission discard all outcomes. Real environments can have advanced in previous rounds.
    pub fn run_batch<S, A: Eq, R: Utility, D>(
        &mut self,
        inputs: impl IntoIterator<Item = Input<S, A>>,
        step: impl FnMut(&[Request<'_, S, A>], &mut Vec<Row<S, A, R>>) -> Result<(), D>,
    ) -> Reply<Vec<Simulated<S, A, R>>, D, C::Error>
    where
        C: Controller<S, A>,
    {
        self.batch(inputs, step, primitive_row, |(outcome, _)| outcome)
    }

    /// Batch form of [`Self::run_scored`]. Append one `(step, score)` per request in order. Each returned `(outcome, score)` belongs to the original input lane.
    /// In a nested batch the inner indices refer to the current request slice.
    ///
    /// # Errors
    ///
    /// As for [`Self::run_batch`]. Every accumulated score must remain finite.
    pub fn run_batch_scored<S, A: Eq, R: Utility, D>(
        &mut self,
        inputs: impl IntoIterator<Item = Input<S, A>>,
        step: impl FnMut(&[Request<'_, S, A>], &mut Vec<Scored<S, A, R>>) -> Result<(), D>,
    ) -> Reply<Vec<ScoredOutcome<S, A, R>>, D, C::Error>
    where
        C: Controller<S, A>,
    {
        self.batch(inputs, step, std::convert::identity, std::convert::identity)
    }

    // Keep the caller's row and output types throughout. Plain batches need neither an extra score buffer nor a second pass to strip corrections.
    fn batch<S, A: Eq, R: Utility, D, T, U>(
        &mut self,
        inputs: impl IntoIterator<Item = Input<S, A>>,
        mut step: impl FnMut(&[Request<'_, S, A>], &mut Vec<T>) -> Result<(), D>,
        scored: impl Fn(T) -> Scored<S, A, R>,
        output: impl Fn(ScoredOutcome<S, A, R>) -> U,
    ) -> Reply<Vec<U>, D, C::Error>
    where
        C: Controller<S, A>,
    {
        let mut controllers = 0;
        let mut ids = Vec::new();
        let mut lanes = inputs
            .into_iter()
            .enumerate()
            .map(|(i, input)| {
                let primitive = self.admit(i, &input.observation, &input.action, &mut ids)?;
                controllers += usize::from(!primitive);
                Ok(Lane::new(input, self, primitive))
            })
            .collect::<Result<Vec<_>, _>>()?;
        drop(ids);
        let mut rows = Vec::new();
        // A single request can use the scalar executor and a stack-allocated dynamics request throughout its trajectory.
        if lanes.len() == 1 {
            let lane = lanes.pop().ok_or(Error::Count)?;
            let lane = self.execute(lane, |s, a| {
                single_step(0, s, a, &mut rows, &mut step).map(&scored)
            })?;
            return Ok(vec![output(lane.finish(0)?)]);
        }
        self.work.decisions = self.work.decisions.saturating_add(lanes.len() as u64);
        let mut commands = Vec::new();
        // Keep stable IDs and output order while dropping completed lanes from the scan. Work scales with the sum of durations even if one lane outlives the others.
        let mut active = lanes.iter_mut().enumerate().collect::<Vec<_>>();
        // Split controller and simulator stages so a bad action in one lane cannot move another in the same round.
        while !active.is_empty() {
            if let [(index, lane)] = active.as_mut_slice() {
                let index = *index;
                self.execute_lane(index, lane, &mut commands, |s, a| {
                    single_step(index, s, a, &mut rows, &mut step).map(&scored)
                })?;
                break;
            }
            let mut interrupted = false;
            if controllers > 0 {
                let mut calls = Vec::with_capacity(controllers);
                calls.extend(active.iter_mut().filter_map(|(i, lane)| lane.call(*i)));
                interrupted = self.select(&calls, &mut commands)?;
                let waiting = active.iter_mut().filter(|(_, l)| !l.primitive);
                for ((i, lane), command) in waiting.zip(commands.drain(..)) {
                    lane.apply(*i, command, interrupted)?;
                }
            }
            let mut requests = Vec::with_capacity(active.len());
            requests.extend(active.iter().filter_map(|(lane, l)| {
                l.pending().map(|action| Request {
                    lane: *lane,
                    action,
                    observation: &l.input.observation,
                })
            }));
            if requests.is_empty() {
                break;
            }
            self.work.dynamics(requests.len());
            step(&requests, &mut rows).map_err(Error::Dynamics)?;
            if rows.len() != requests.len() {
                return Err(Error::Count);
            }
            let interrupted = interrupted || self.interrupted();
            for ((_, lane), row) in active
                .iter_mut()
                .filter(|(_, l)| l.pending().is_some())
                .zip(rows.drain(..))
            {
                lane.advance(scored(row), interrupted)
                    .map_err(Error::Return)?;
            }
            if controllers == 0 {
                break;
            }
            // Primitive lanes cannot survive the first dynamics call.
            active.retain(|(_, lane)| lane.stop.is_none());
            controllers = active.len();
        }
        lanes
            .into_iter()
            .enumerate()
            .map(|(i, l)| l.finish(i).map(&output))
            .collect()
    }

    // Snapshot once for all lanes after inference. Carry the request through the mandatory first step even if another worker clears the flag meanwhile.
    fn select<S, A, D>(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<bool, Error<D, C::Error>>
    where
        C: Controller<S, A>,
    {
        self.work.controller_batches = self.work.controller_batches.saturating_add(1);
        self.work.controller_queries = self
            .work
            .controller_queries
            .saturating_add(calls.len() as u64);
        self.controller
            .commands(calls, out)
            .map_err(Error::Controller)?;
        if out.len() != calls.len() {
            return Err(Error::Count);
        }
        Ok(self.interrupted())
    }
}

impl Work {
    fn dynamics(&mut self, rows: usize) {
        self.environment_steps = self.environment_steps.saturating_add(rows as u64);
        self.dynamics_batches = self.dynamics_batches.saturating_add(1);
    }
}
