//! Check the root schedule once per batch. Each row owns its cursor and random streams.

use super::{Error, Halving, Node, Rng, Tree, TreeConfig, Widening, Worlds};
use crate::alloc::Rounds;

pub(crate) struct Prepared {
    config: TreeConfig,
    rounds: Option<Rounds>,
}

impl TreeConfig {
    // Slot zero wins by schedule with a single proposal or one extra vote
    // in fixed coverage. Once UCT takes over the same remainder proves nothing.
    pub(crate) fn forced_first_width(self) -> Option<u32> {
        let last = self.simulations.checked_sub(1)?;
        if last == 0 || self.actions == Widening::ONE {
            return Some(1);
        }
        let Widening::Fixed(width) = self.actions else {
            return None;
        };
        (self.schedule.slot(last, width.get() as usize) == Some(0)).then_some(width.get())
    }

    pub(crate) fn prepare(self, minimum: Option<u32>) -> Result<Prepared, Error> {
        let rounds = match minimum {
            Some(k) => Some(self.halving_rounds(k)?),
            None => {
                self.check()?;
                None
            }
        };
        Ok(Prepared {
            config: self,
            rounds,
        })
    }
}

impl Prepared {
    pub(crate) fn halving(&self) -> Option<impl Fn(u64) -> Result<Halving, Error> + '_> {
        let rounds = self.rounds.as_ref()?;
        let paired = self.config.pairs_outcomes();
        Some(move |seed| Halving::from_rounds(rounds.clone(), seed, paired))
    }

    pub(crate) fn start<S, A: Copy>(&self, root: S, seed: u64) -> Result<Tree<S, A>, Error> {
        let config = self.config;
        let halving = self
            .halving()
            .map(|make| make(seed).map(Box::new))
            .transpose()?;
        let mut rng = Rng::new(seed);
        let worlds = Worlds::new(&mut rng, config.schedule.scenarios);
        Ok(Tree {
            config,
            nodes: vec![Node::new(root)],
            path: Vec::new(),
            rng,
            worlds,
            sums: (halving.is_some() || config.schedule.initial_rounds > 1).then(Default::default),
            halving,
            pending: None,
            completed: 0,
            sampled: 0,
            review_at: 0,
            edges: 0,
        })
    }

    // The last phase can have more slots than the survivor floor, even if
    // only a few of them receive an extra visit. Pooling can shrink this set.
    #[cfg(feature = "rl")]
    pub(crate) fn retained_slots(self) -> usize {
        match self.rounds {
            Some(rounds) => rounds.last().map_or(0, |(width, _)| width as usize),
            None => self.config.actions.draws(self.config.simulations) as usize,
        }
    }

    // Only when every visit opens a fresh transition and all slots are known in advance can a batch score a whole round before backing up.
    #[cfg(feature = "rl")]
    pub(crate) fn sweep_width(&self) -> Option<u32> {
        let config = self.config;
        if let Some(rounds) = &self.rounds {
            let mut phases = rounds.clone().peekable();
            let width = phases.peek()?.0;
            if config.outcomes != Widening::Always {
                // Survivors see every complete round. Only the final round can be partial, so a slot in it attains this maximum. Each term is bounded by the visits in that phase.
                let most = phases.map(|(active, visits)| visits.div_ceil(active)).sum();
                if config.outcomes.draws(most) != most {
                    return None;
                }
            }
            return Some(width);
        }
        // Multiple initial UCT rounds require a fixed menu. One round
        // covers the budget exactly when each visit opens a new action.
        let width = config.actions.draws(config.simulations);
        let rounds = config.simulations.div_ceil(width);
        (rounds <= config.schedule.initial_rounds && config.outcomes.draws(rounds) == rounds)
            .then_some(width)
    }
}
