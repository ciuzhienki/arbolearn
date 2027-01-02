//! Three one-round plans, immediate rejection, and a fully scored table.

use super::{Answer, Draw, Input, Mode, Rng};
use crate::input::{HIGH, LOW};
use crate::sampler::{Plan, below};
use arbolearn::root::{Posterior, VisitSampler};

struct Ticket {
    reply: usize,
    height: u64,
}

pub struct Literal {
    paid: Vec<usize>,
    tickets: Vec<Ticket>,
    ends: [usize; 4],
}

fn cumulative(masses: impl Iterator<Item = u128>) -> Vec<u128> {
    let mut sum = 0;
    masses
        .map(|w| {
            sum += w;
            sum
        })
        .collect()
}

fn pick(ends: &[u128], rng: &mut Rng) -> usize {
    let x = below(&mut || rng.next_u64(), *ends.last().unwrap());
    ends.partition_point(|&end| end <= x)
}

impl Literal {
    // Precompute the exact conditional coin on every proposal. No second pass over the whole menu, no hidden labels, or extra value readout.
    fn new(p: &[u64], rng: &mut Rng) -> Self {
        let ends = cumulative(p.iter().map(|&n| u128::from(n)));
        let mut slots = vec![usize::MAX; p.len()];
        let mut paid = Vec::new();
        let mut tickets = Vec::with_capacity(32);
        let ends = std::array::from_fn(|_| {
            loop {
                let i = pick(&ends, rng);
                if slots[i] == usize::MAX {
                    slots[i] = paid.len();
                    paid.push(i);
                }
                let height = below(&mut || rng.next_u64(), HIGH.into()) as u64;
                tickets.push(Ticket {
                    reply: slots[i],
                    height,
                });
                if height < LOW {
                    break;
                }
            }
            tickets.len()
        });
        Self {
            paid,
            tickets,
            ends,
        }
    }

    fn finish(&self, scores: &[Draw]) -> Answer {
        let mut start = 0;
        self.ends.map(|end| {
            let win = self.tickets[start..end]
                .iter()
                .find(|t| t.height < scores[t.reply].m)
                .unwrap();
            start = end;
            scores[win.reply]
        })
    }
}

pub enum Packet {
    Shared(Posterior),
    Earlier(Plan),
    Literal(Literal),
}

impl Packet {
    pub fn new(
        mode: Mode,
        row: Input<'_>,
        rng: &mut Rng,
        index: Option<&mut VisitSampler>,
    ) -> Self {
        let p = &row.row().prior;
        match mode {
            Mode::Endpoint => {
                Self::Earlier(Plan::draw(p, LOW, HIGH, 4, &mut || rng.next_u64()).unwrap())
            }
            Mode::Literal => Self::Literal(Literal::new(p, rng)),
            _ => {
                let mut fresh;
                let index = if let Some(tree) = index {
                    tree
                } else {
                    fresh = p.iter().copied().collect::<VisitSampler>();
                    &mut fresh
                };
                Self::Shared(index.posterior(4, LOW..=HIGH, rng).unwrap())
            }
        }
    }

    pub fn slots(&self) -> &[usize] {
        match self {
            Self::Shared(p) => p.slots(),
            Self::Earlier(p) => p.needs(),
            Self::Literal(p) => &p.paid,
        }
    }

    pub fn finish(self, scores: Vec<Draw>, rng: &mut Rng) -> Answer {
        let m = || scores.iter().map(|s| s.m).collect::<Vec<_>>();
        match self {
            Self::Shared(plan) => {
                let ids = plan.finish(&m(), rng).unwrap();
                std::array::from_fn(|k| *scores.iter().find(|s| s.i == ids[k]).unwrap())
            }
            Self::Earlier(plan) => {
                let winners = plan.finish(&m(), &mut || rng.next_u64()).unwrap();
                std::array::from_fn(|k| scores[winners[k]])
            }
            Self::Literal(lists) => lists.finish(&scores),
        }
    }
}

pub struct Dense {
    ends: Vec<u128>,
    scores: Vec<Draw>,
}

impl Dense {
    pub fn new(input: Input<'_>, scores: Vec<Draw>) -> Self {
        let ends = cumulative(
            scores
                .iter()
                .zip(&input.row().prior)
                .map(|(s, &p)| u128::from(p) * u128::from(s.m)),
        );
        Self { ends, scores }
    }

    pub fn answer(&self, rng: &mut Rng) -> Answer {
        std::array::from_fn(|_| self.scores[pick(&self.ends, rng)])
    }
}

pub fn immediate(input: Input<'_>, rng: &mut Rng, paid: &mut usize) -> Answer {
    let p = &input.row().prior;
    let ends = cumulative(p.iter().map(|&n| u128::from(n)));
    let mut replies = vec![None; p.len()];
    std::array::from_fn(|_| {
        loop {
            let i = pick(&ends, rng);
            let answer = *replies[i].get_or_insert_with(|| {
                *paid += 1;
                input.score(i)
            });
            if below(&mut || rng.next_u64(), HIGH.into()) < answer.m.into() {
                break answer;
            }
        }
    })
}
