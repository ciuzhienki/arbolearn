//! Fixed programs and closed-loop policies for option execution.

use super::{Call, Command, Controller, Discrete, Invalid, OptionIds};
use crate::rl::{_runner::reanalyze_indexed, BatchError, BatchPolicy};
use crate::rng::mix64;
use std::convert::Infallible;
use std::num::NonZeroUsize;

// End offsets allow random access to an expanded program without materializing a possibly exponential primitive sequence.
#[derive(Clone, Debug)]
enum Part<A> {
    Primitive(A),
    Program(usize),
}

#[derive(Clone, Debug)]
struct Program<A> {
    id: A,
    parts: Vec<(usize, Part<A>)>,
    length: usize,
}

/// Fixed sequences, possibly composed from previous programs. A sequence finishes early if its next primitive becomes unavailable.
#[derive(Clone, Debug)]
pub struct Sequences<A = usize> {
    programs: Vec<Program<A>>,
}

impl<A> Default for Sequences<A> {
    fn default() -> Self {
        Self {
            programs: Vec::new(),
        }
    }
}

impl<A> OptionIds for Sequences<A> {
    type Id = A;

    fn option_ids(&self) -> impl Iterator<Item = &A> {
        self.programs.iter().map(|p| &p.id)
    }

    fn reserved_ids(&self) -> impl Iterator<Item = &A> {
        self.programs.iter().flat_map(|p| {
            p.parts.iter().filter_map(|(_, part)| match part {
                Part::Primitive(action) => Some(action),
                Part::Program(_) => None,
            })
        })
    }
}

impl<A: Eq> Sequences<A> {
    /// Add a nonempty sequence. Earlier options can be used as actions here. All other actions reserve primitive IDs. Forward references and cycles are excluded by construction.
    ///
    /// # Errors
    ///
    /// Rejects duplicate IDs, empty programs, and expanded lengths that overflow a `usize`. The existing programs are unchanged on error.
    pub fn insert(&mut self, id: A, actions: impl IntoIterator<Item = A>) -> Result<(), Invalid> {
        if self.programs.iter().any(|p| {
            p.id == id
                || p.parts
                    .iter()
                    .any(|(_, part)| matches!(part, Part::Primitive(a) if *a == id))
        }) {
            return Err(Invalid::Collision);
        }
        let mut parts = Vec::new();
        let mut length = 0usize;
        for action in actions {
            if action == id {
                return Err(Invalid::Collision);
            }
            let (size, part) = self
                .programs
                .iter()
                .enumerate()
                .find(|(_, p)| p.id == action)
                .map_or((1, Part::Primitive(action)), |(index, p)| {
                    (p.length, Part::Program(index))
                });
            length = length.checked_add(size).ok_or(Invalid::Length)?;
            parts.push((length, part));
        }
        if parts.is_empty() {
            return Err(Invalid::Empty);
        }
        self.programs.push(Program { id, parts, length });
        Ok(())
    }

    fn available<S>(&self, program: &Program<A>, observation: &Discrete<S, A>) -> bool {
        self.get(program, 0)
            .is_some_and(|a| observation.actions.contains(a))
    }

    fn get<'a>(&'a self, mut program: &'a Program<A>, mut index: usize) -> Option<&'a A> {
        loop {
            let part = program.parts.partition_point(|(end, _)| *end <= index);
            let (end, entry) = program.parts.get(part)?;
            match entry {
                Part::Primitive(a) => return Some(a),
                Part::Program(child) => {
                    program = self.programs.get(*child)?;
                    index -= *end - program.length;
                }
            }
        }
    }
}

impl<S, A: Eq + Clone> Controller<S, A> for Sequences<A> {
    type Error = Infallible;

    fn duration_bound(&self, observation: &Discrete<S, A>, id: &A) -> Option<NonZeroUsize> {
        let program = self.programs.iter().find(|p| p.id == *id)?;
        NonZeroUsize::new(program.length).filter(|_| self.available(program, observation))
    }

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        for program in &self.programs {
            if self.available(program, observation) {
                out.push(program.id.clone());
            }
        }
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        out.extend(calls.iter().map(|call| {
            self.programs
                .iter()
                .find(|p| p.id == *call.option)
                .and_then(|p| self.get(p, call.elapsed))
                .filter(|a| call.observation.actions.contains(a))
                .map_or(Command::Finish, |a| Command::Act(a.clone()))
        }));
        Ok(())
    }
}

/// One closed-loop option backed by an existing [`BatchPolicy`]. Initiation uses the primitive observation. Test termination after each step, before submitting the surviving lanes for inference. Each inner decision is a fresh root, as in [`crate::rl::reanalyze`], and keeps the original [`Call::lane`] even as other options finish. Store any necessary history in the observation.
#[derive(Clone, Debug)]
pub struct PolicyOption<A, P, I, T> {
    pub id: A,
    pub policy: P,
    pub initiate: I,
    /// The predicate receives its own derived [`Call::seed`]. A stochastic
    /// termination test can start an RNG from it without reusing the
    /// policy's first draw.
    pub terminate: T,
}

impl<A, P, I, T> OptionIds for PolicyOption<A, P, I, T> {
    type Id = A;

    fn option_ids(&self) -> impl Iterator<Item = &A> {
        std::iter::once(&self.id)
    }
}

impl<S: Clone, A: Clone, P, I, T> Controller<S, A> for PolicyOption<A, P, I, T>
where
    P: BatchPolicy<Discrete<S, A>, Action = A>,
    I: Fn(&Discrete<S, A>) -> bool,
    T: Fn(&Call<'_, S, A>) -> bool,
{
    type Error = BatchError<Infallible, P::Error>;

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        if (self.initiate)(observation) {
            out.push(self.id.clone());
        }
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        // A dense prefix needs no slot table. Store only active rows after the first completion, evaluating each termination predicate exactly once.
        let start = out.len();
        let mut prefix = 0;
        let mut later = Vec::new();
        for (slot, call) in calls.iter().enumerate() {
            if call.elapsed > 0 {
                // A shared draw would condition the action on surviving this test.
                // Keep the original policy stream even when termination is random.
                let seed = mix64(call.seed.wrapping_add(u64::from_be_bytes(*b"opt.stop")));
                if (self.terminate)(&Call { seed, ..*call }) {
                    continue;
                }
            }
            if slot == prefix {
                prefix += 1;
            } else {
                if later.is_empty() {
                    later.reserve_exact(calls.len() - slot);
                }
                later.push((slot, call));
            }
        }
        let active = calls
            .iter()
            .take(prefix)
            .enumerate()
            .chain(later.iter().copied());
        let decisions = reanalyze_indexed(
            &mut self.policy,
            active.clone().map(|(_, c)| (c.lane, c.seed, c.observation)),
        )?;
        // Only publish a validated batch. Leave the output buffer intact for a retry on error.
        out.resize_with(start + calls.len(), || Command::Finish);
        for ((slot, _), decision) in active.zip(decisions) {
            // Slots were appended in this call and reanalyze validated the row count.
            if let Some(entry) = out.get_mut(start + slot) {
                *entry = Command::Act(decision.action);
            }
        }
        Ok(())
    }
}
