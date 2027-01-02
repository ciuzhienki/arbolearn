//! Give a controller its own observation and primitive conventions.

use super::{Call, Command, Controller, Discrete, Error, OptionIds};
use std::{convert::Infallible, num::NonZeroUsize};

/// Transfer a controller to local state keys while the outer policy, planner,
/// and dynamics retain the original observations and primitive actions.
///
/// Supply a deterministic view of the currently legal primitives. An empty
/// view hides the option and ends an active invocation. Only a local
/// [`Command::Act`] goes through `restore`, with the original observation at
/// **that step**. Use `|_, action| action` for unchanged action labels.
///
/// The controller keeps its option IDs and reservations. Keep option IDs
/// distinct from primitives in both views. In a nested executor the child's
/// options are primitives to this layer, so include their labels in both
/// maps when delegating to them. A malformed local action fails before
/// restoration. [`super::Options`] checks the restored action against the
/// original menu before submitting it to the environment.
///
/// ```
/// use arbolearn::rl::{Discrete, options::{Demonstration, Options, Projected, Skills}};
/// use std::num::NonZeroUsize;
///
/// let path = Demonstration { steps: vec![(0, 0), (1, 0)], end: 2, gain: 1. };
/// let skills = Skills::discover(&[path.clone(), path], [2])?;
/// // A direction bit changes which physical action means "forward".
/// type View = Discrete<(usize, bool), usize>;
/// let flip = |s: &View, a: usize| a ^ usize::from(s.state.1);
/// let local = Projected::new(&skills, |s: &View| {
///     Discrete::new(s.state.0, s.actions.iter().map(|&a| flip(s, a)).collect::<Vec<_>>())
/// }, flip);
/// let options = Options::new(local, 0.9, NonZeroUsize::new(4).unwrap())?;
/// let menu = options.menu(Discrete::new((0, true), [1]))?;
/// assert_eq!(menu.state, (0, true));
/// assert_eq!(menu.actions, [1, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Projected<C, V, M> {
    pub controller: C,
    view: V,
    restore: M,
}

impl<C, V, M> Projected<C, V, M> {
    /// Keep the controller's state and process its active lanes in one batch.
    /// A single call needs no temporary buffers beyond the supplied view.
    pub fn new<S, K, A>(controller: C, view: V, restore: M) -> Self
    where
        C: Controller<K, A>,
        V: Fn(&Discrete<S, A>) -> Discrete<K, A>,
        M: Fn(&Discrete<S, A>, A) -> A,
    {
        Self {
            controller,
            view,
            restore,
        }
    }
}

impl<C: OptionIds, V, M> OptionIds for Projected<C, V, M> {
    type Id = C::Id;

    fn option_ids(&self) -> impl Iterator<Item = &Self::Id> {
        self.controller.option_ids()
    }

    fn reserved_ids(&self) -> impl Iterator<Item = &Self::Id> {
        self.controller.reserved_ids()
    }
}

fn project<'a, S, K, A>(call: &Call<'a, S, A>, observation: &'a Discrete<K, A>) -> Call<'a, K, A> {
    Call {
        observation,
        option: call.option,
        lane: call.lane,
        elapsed: call.elapsed,
        seed: call.seed,
    }
}

impl<S, K, A: Eq, C, V, M> Controller<S, A> for Projected<C, V, M>
where
    C: Controller<K, A>,
    V: Fn(&Discrete<S, A>) -> Discrete<K, A>,
    M: Fn(&Discrete<S, A>, A) -> A,
{
    type Error = Error<Infallible, C::Error>;

    fn duration_bound(&self, observation: &Discrete<S, A>, id: &A) -> Option<NonZeroUsize> {
        let local = (self.view)(observation);
        local.actions.first()?;
        self.controller.duration_bound(&local, id)
    }

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        let local = (self.view)(observation);
        if !local.actions.is_empty() {
            self.controller.offer(&local, out);
        }
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        let start = out.len();
        match calls {
            [] => return Ok(()),
            [call] => {
                let local = (self.view)(call.observation);
                if local.actions.is_empty() {
                    out.push(Command::Finish);
                    return Ok(());
                }
                submit(&mut self.controller, &[project(call, &local)], out)?;
            }
            _ => {
                let views: Vec<_> = calls.iter().map(|c| (self.view)(c.observation)).collect();
                let mut active = Vec::with_capacity(calls.len());
                for (call, observation) in calls.iter().zip(&views) {
                    if !observation.actions.is_empty() {
                        active.push(project(call, observation));
                    }
                }
                submit(&mut self.controller, &active, out)?;
                if active.len() < calls.len() {
                    // Expand in reverse so every unconsumed reply stays at the front.
                    out.resize_with(start + calls.len(), || Command::Finish);
                    let mut end = start + active.len();
                    for (i, local) in views.iter().enumerate().rev() {
                        if !local.actions.is_empty() {
                            end -= 1;
                            out.swap(start + i, end);
                        }
                    }
                }
            }
        }
        for (call, reply) in calls.iter().zip(out.iter_mut().skip(start)) {
            *reply = match std::mem::replace(reply, Command::Finish) {
                Command::Act(a) => Command::Act((self.restore)(call.observation, a)),
                stop => stop,
            };
        }
        Ok(())
    }
}

// Validate local actions before a mapping can make a malformed action appear legal.
fn submit<K, A: Eq, C: Controller<K, A>>(
    controller: &mut C,
    calls: &[Call<'_, K, A>],
    out: &mut Vec<Command<A>>,
) -> Result<(), Error<Infallible, C::Error>> {
    if calls.is_empty() {
        return Ok(());
    }
    let start = out.len();
    let result = controller
        .commands(calls, out)
        .map_err(Error::Controller)
        .and_then(|()| {
            if out.len().checked_sub(start) != Some(calls.len()) {
                return Err(Error::Count);
            }
            for (c, command) in calls.iter().zip(out.iter().skip(start)) {
                if let Command::Act(a) = command
                    && !c.observation.actions.contains(a)
                {
                    return Err(Error::Unavailable { lane: c.lane });
                }
            }
            Ok(())
        });
    if result.is_err() {
        out.truncate(start);
    }
    result
}
