//! Batch compatible option calls without consulting initiation again.

use super::{Call, Command, Controller, Discrete, Invalid};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// Static option identities for a controller used in [`Combined`].
///
/// Include every option that [`Controller::offer`] can append, even when
/// unavailable in the current state. Keep these identities fixed for the
/// lifetime of the combination. A combination ignores offers outside the
/// declaring controller's vocabulary. Ordinary controllers can omit this trait.
pub trait OptionIds {
    type Id;

    /// List each owned option exactly once. The order of [`Controller::offer`]
    /// still determines menu order.
    fn option_ids(&self) -> impl Iterator<Item = &Self::Id>;

    /// IDs that another controller must not use for options, such as
    /// primitive labels in a program or retired IDs from a skill library.
    /// Both controllers may use the same primitives.
    fn reserved_ids(&self) -> impl Iterator<Item = &Self::Id> {
        std::iter::empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// Two option controllers on one menu. Nest combinations to add more.
/// The left controller offers its options first. Each active controller
/// receives one batch in its original relative order, with the same lanes,
/// elapsed times, and seeds. [`super::Work`] counts the outer calls.
///
/// ```
/// use arbolearn::rl::{Discrete, options::{Combined, Options, Sequences}};
/// use std::num::NonZeroUsize;
///
/// let mut short = Sequences::default();
/// short.insert(3, [1, 0])?;
/// let mut long = Sequences::default();
/// long.insert(2, [0, 1, 1])?;
/// let choices = Combined::new(short, long)?;
/// let options = Options::new(choices, 0.9, NonZeroUsize::new(8).unwrap())?;
/// assert_eq!(options.menu(Discrete::new(0, [0, 1]))?.actions, [0, 1, 3, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Combined<L, R, A = usize> {
    left: L,
    right: R,
    owners: BTreeMap<A, Side>,
}

impl<L, R, A> Combined<L, R, A>
where
    L: OptionIds<Id = A>,
    R: OptionIds<Id = A>,
    A: Ord + Clone,
{
    /// Register the owner of each option once. An option can keep running
    /// after leaving the states where it is allowed to start.
    ///
    /// # Errors
    ///
    /// Rejects duplicate option IDs and aliases of the other controller's
    /// reserved IDs, even if the two options are never offered together.
    pub fn new(left: L, right: R) -> Result<Self, Invalid> {
        let mut owners = BTreeMap::new();
        let ids = left
            .option_ids()
            .map(|id| (id, Side::Left))
            .chain(right.option_ids().map(|id| (id, Side::Right)));
        for (id, side) in ids {
            if owners.insert(id.clone(), side).is_some() {
                return Err(Invalid::Collision);
            }
        }
        if left
            .reserved_ids()
            .any(|id| owners.get(id) == Some(&Side::Right))
            || right
                .reserved_ids()
                .any(|id| owners.get(id) == Some(&Side::Left))
        {
            return Err(Invalid::Collision);
        }
        Ok(Self {
            left,
            right,
            owners,
        })
    }

    /// Inspect the two controllers, including their own work counters.
    pub fn controllers(&self) -> (&L, &R) {
        (&self.left, &self.right)
    }

    /// Recover the individual controllers before changing the option IDs.
    pub fn into_controllers(self) -> (L, R) {
        (self.left, self.right)
    }
}

impl<L: OptionIds<Id = A>, R: OptionIds<Id = A>, A> OptionIds for Combined<L, R, A> {
    type Id = A;

    fn option_ids(&self) -> impl Iterator<Item = &A> {
        self.owners.keys()
    }

    fn reserved_ids(&self) -> impl Iterator<Item = &A> {
        self.left.reserved_ids().chain(self.right.reserved_ids())
    }
}

/// A child controller failed or its replies cannot be matched to requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombinedError<L, R> {
    Left(L),
    Right(R),
    /// No controller declared this ID.
    Unknown {
        lane: usize,
    },
    /// The child returned the wrong number of commands.
    Count,
}

impl<L: std::fmt::Debug, R: std::fmt::Debug> std::fmt::Display for CombinedError<L, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Left(e) => write!(f, "left controller failed ({e:?})"),
            Self::Right(e) => write!(f, "right controller failed ({e:?})"),
            Self::Unknown { lane } => write!(f, "unknown option in lane {lane}"),
            Self::Count => f.write_str("wrong child command count"),
        }
    }
}

impl<L: std::fmt::Debug, R: std::fmt::Debug> std::error::Error for CombinedError<L, R> {}

impl<S, A: Ord, L: Controller<S, A>, R: Controller<S, A>> Controller<S, A> for Combined<L, R, A> {
    type Error = CombinedError<L::Error, R::Error>;

    fn duration_bound(&self, observation: &Discrete<S, A>, id: &A) -> Option<NonZeroUsize> {
        match self.owners.get(id)? {
            Side::Left => self.left.duration_bound(observation, id),
            Side::Right => self.right.duration_bound(observation, id),
        }
    }

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        let start = out.len();
        self.left.offer(observation, out);
        let split = out.len();
        self.right.offer(observation, out);
        // A stale custom offer must never start the other controller at
        // a key where its initiation condition failed. Preserve any prefix
        // appended by a parent before it delegated this part of the menu.
        let mut position = 0;
        out.retain(|id| {
            let slot = position;
            position += 1;
            if slot < start {
                return true;
            }
            let expected = if slot < split {
                Side::Left
            } else {
                Side::Right
            };
            self.owners.get(id) == Some(&expected)
        });
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        let Some(first) = calls.first() else {
            return Ok(());
        };
        let owner = |call: &Call<'_, S, A>| {
            self.owners
                .get(call.option)
                .copied()
                .ok_or(CombinedError::Unknown { lane: call.lane })
        };
        // Scalar requests and batches with one owner need no temporary rows.
        let initial = owner(first)?;
        let mut sides = Vec::new();
        for (i, call) in calls.iter().enumerate().skip(1) {
            let side = owner(call)?;
            if sides.is_empty() {
                if side == initial {
                    continue;
                }
                sides.reserve_exact(calls.len());
                sides.resize(i, initial);
            }
            sides.push(side);
        }
        let mut submit = |side, rows: &[Call<'_, S, A>], commands: &mut Vec<Command<A>>| {
            let start = commands.len();
            let result = match side {
                Side::Left => self
                    .left
                    .commands(rows, commands)
                    .map_err(CombinedError::Left),
                Side::Right => self
                    .right
                    .commands(rows, commands)
                    .map_err(CombinedError::Right),
            };
            if result.is_err() || commands.len().checked_sub(start) != Some(rows.len()) {
                commands.truncate(start);
                result?;
                return Err(CombinedError::Count);
            }
            Ok(())
        };
        if sides.is_empty() {
            return submit(initial, calls, out);
        }

        // A lane ID belongs to the caller and can be sparse or out of order.
        // Scatter by position, validating each child before publishing replies.
        let mut rows = Vec::with_capacity(calls.len());
        let mut infer = |side| {
            rows.clear();
            rows.extend(
                calls
                    .iter()
                    .zip(&sides)
                    .filter_map(|(call, &s)| (s == side).then_some(*call)),
            );
            let mut commands = Vec::with_capacity(rows.len());
            submit(side, &rows, &mut commands)?;
            Ok::<_, Self::Error>(commands.into_iter())
        };
        let mut left = infer(Side::Left)?;
        let mut right = infer(Side::Right)?;
        out.reserve(calls.len());
        for side in sides {
            let command = match side {
                Side::Left => left.next(),
                Side::Right => right.next(),
            };
            out.push(command.ok_or(CombinedError::Count)?);
        }
        Ok(())
    }
}
