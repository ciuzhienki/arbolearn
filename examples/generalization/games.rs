//! Exact scoring for known winning moves and private simultaneous play.

use super::{Measurement, Panel, Result, Trial, common::Pile};
use arbolearn::game::{Game as Rules, GeneralSum, Player, ZeroSum};
use arbolearn::sampled::{Game, Turn};
use std::cell::Cell;

struct Take<'a> {
    pile: Pile,
    steps: &'a Cell<usize>,
}

impl Game for Take<'_> {
    type Action = u8;
    type Key = (u8, Player);
    type Utility = ZeroSum;
    fn turn(&self) -> Turn<ZeroSum> {
        self.pile
            .outcome()
            .map_or(Turn::Decision(self.pile.to_move()), Turn::Terminal)
    }
    fn information(&self, _: Player) -> Self::Key {
        (self.pile.stones, self.pile.player)
    }
    fn action_count(&self, _: Player) -> usize {
        usize::from(self.pile.stones.min(2))
    }
    fn action(&self, _: Player, index: usize) -> u8 {
        1 + index as u8
    }
    fn play(&mut self, actions: &[u8]) {
        if let [a] = actions {
            self.steps.set(self.steps.get() + 1);
            self.pile.play(*a);
        }
    }
}

fn take(trial: Trial) -> Result<Measurement> {
    let [_, _, mut search] = trial.streams();
    // Balance the eight winnable starts up to twelve stones across both player coordinates. The oracle never enters the sampler.
    let stones = 1 + (trial.seed % 2) as u8 + 3 * ((trial.seed / 2) % 4) as u8;
    let player = ((trial.seed / 8) % 2) as Player;
    let steps = Cell::new(0);
    let out = trial.search(player, search.next_u64(), |_| Take {
        pile: Pile { stones, player },
        steps: &steps,
    })?;
    let chosen = out.best().ok_or("missing move")?;
    Ok(Measurement {
        score: f64::from(chosen == stones % 3),
        real: 0,
        roots: 1,
        simulated: steps.get(),
        audit: None,
    })
}

// Adapt the private-bit task in src/sampled/_tests/_joint.rs. A reporter observes its bit. A guesser knows only the public prior. The reporter earns a bonus for coordination, preserving a strict incentive for truth.
struct Signals {
    bit: bool,
    result: Option<GeneralSum<2>>,
}

fn payoff(bit: bool, guess: bool, report: bool) -> GeneralSum<2> {
    let matched = f64::from(guess == report);
    GeneralSum([matched, f64::from(bit == report) * (1. + matched) * 0.5])
}

impl Game for Signals {
    type Action = bool;
    type Key = Option<bool>;
    type Utility = GeneralSum<2>;
    fn turn(&self) -> Turn<Self::Utility> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, p: Player) -> Self::Key {
        (p == 1).then_some(self.bit)
    }
    fn action_count(&self, _: Player) -> usize {
        2
    }
    fn action(&self, _: Player, index: usize) -> bool {
        index == 1
    }
    fn play(&mut self, actions: &[bool]) {
        if let [guess, report] = actions {
            self.result = Some(payoff(self.bit, *guess, *report));
        }
    }
}

pub(super) struct Strategies {
    pub majority: bool,
    pub public: arbolearn::sampled::Outcome<bool>,
    pub private: [arbolearn::sampled::Outcome<bool>; 2],
}

impl Strategies {
    pub fn fit(trial: Trial, majority: bool) -> Result<Self> {
        Self::allocated(trial, majority, [trial.budget; 2], 0.8)
    }

    fn allocated(trial: Trial, majority: bool, reports: [u32; 2], prior: f64) -> Result<Self> {
        let [_, _, mut search] = trial.streams();
        let mut strategy = |signal: Option<bool>, budget| -> Result<_> {
            let trial = Trial { budget, ..trial };
            let observer = u8::from(signal.is_some());
            trial.search(observer, search.next_u64(), |rng| Signals {
                bit: signal.unwrap_or_else(|| {
                    if rng.open01() < prior {
                        majority
                    } else {
                        !majority
                    }
                }),
                result: None,
            })
        };
        let public = strategy(None, trial.budget)?;
        if public.information_sets > 3 {
            return Err("private information leak".into());
        }
        let [negative, positive] = reports;
        Ok(Self {
            majority,
            public,
            private: [
                strategy(Some(false), negative)?,
                strategy(Some(true), positive)?,
            ],
        })
    }

    pub fn score(&self, other: &Self, player: Player) -> Result<f64> {
        let mut score = 0.;
        for (bit, private) in [false, true].into_iter().zip(&other.private) {
            let prior = if bit == self.majority { 0.8 } else { 0.2 };
            for g in &self.public.policy {
                for r in &private.policy {
                    let reward = payoff(bit, g.action, r.action);
                    let value = reward.0.get(usize::from(player)).ok_or("missing player")?;
                    score += prior * g.probability * r.probability * value;
                }
            }
        }
        Ok(score)
    }
}

#[cfg(test)]
#[path = "allocation.rs"]
mod allocation;
#[cfg(test)]
#[path = "multistage.rs"]
mod multistage;

fn joint(trial: Trial, player: Player) -> Result<Measurement> {
    let policies = Strategies::fit(trial, trial.seed.is_multiple_of(2))?;
    let score = policies.score(&policies, player)?;
    Ok(Measurement {
        score,
        real: 0,
        roots: 3,
        simulated: 3 * trial.budget as usize,
        audit: None,
    })
}

pub(super) fn run(panel: &Panel) -> Result<()> {
    panel.compare("take-away", take)?;
    panel.compare("public-guesser", |trial| joint(trial, 0))?;
    panel.compare("private-reporter", |trial| joint(trial, 1))?;
    Ok(())
}
