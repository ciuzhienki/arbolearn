//! A fall and a wall return to the same cell with different costs.

use super::{Request, advance};
use arbolearn::{
    rl::{
        Discrete, Env, Step,
        options::{Call, Command, Controller, Input, Options, Outcome, Stop, Work},
    },
    rng::Rng,
    utility::Continuation,
};
use arbolearn_envs::{CliffWalking, Error};
use std::{convert::Infallible, num::NonZeroUsize};

const N: usize = 0;
const E: usize = 1;
const S: usize = 2;
const W: usize = 3;
const SKILL: usize = 4;
const GAMMA: f64 = 0.97;

// Only the comparison methods and the checker see complete programs.
const EXPECTED: [&[usize]; 4] = [&[E, E, E, N], &[S], &[S, E, W, N], &[S, E]];
type View = Discrete<usize, usize>;
type Query<'a> = Request<'a, usize, usize>;

#[derive(Debug, Default, PartialEq)]
struct Policy {
    east: [bool; 4],
    queries: Vec<(usize, usize, u64)>,
}

impl Controller<usize> for Policy {
    type Error = Infallible;

    fn offer(&self, _: &View, out: &mut Vec<usize>) {
        out.push(SKILL);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Infallible> {
        for call in calls {
            self.queries.push((call.lane, call.elapsed, call.seed));
            let east = &mut self.east[call.lane];
            out.push(match call.elapsed {
                0 => {
                    *east = call.seed & 1 == 1;
                    Command::Act(if *east { E } else { S })
                }
                1 => Command::Act(E),
                2 => Command::Act(if *east { E } else { W }),
                3 => Command::Act(N),
                _ => Command::Finish,
            });
        }
        Ok(())
    }
}

#[derive(Clone)]
struct World {
    env: CliffWalking,
    rng: Rng,
    time: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Direct,
    Prefix,
    Tail,
    One,
}

#[derive(PartialEq, Eq)]
struct Key {
    cell: usize,
    time: usize,
    random: [u64; 4],
    extra: &'static [usize],
}

#[derive(Debug, Default, PartialEq)]
struct Evidence {
    commands: Vec<usize>,
    replies: Vec<Step<View>>,
    falls: Vec<usize>,
    random: [u64; 4],
}

struct Panel {
    mode: Mode,
    worlds: [World; 4],
    evidence: [Evidence; 4],
    groups: Vec<(usize, Key)>,
    costs: Vec<usize>,
}

impl Panel {
    fn step(&mut self, requests: &[Query<'_>], out: &mut Vec<Step<View>>) -> Result<(), Error> {
        let mut cost = 0;
        let mut simulate = |w: &mut World, r: &Query<'_>| {
            cost += 1;
            w.time += 1;
            w.env.step(r.action, &mut w.rng)
        };
        if self.mode == Mode::Direct {
            for r in requests {
                out.push(simulate(&mut self.worlds[r.lane], r)?);
            }
        } else {
            // Every world here uses the same map, simulator, and shared draw.
            advance(
                requests,
                &mut self.worlds,
                out,
                &mut self.groups,
                |w, r| {
                    Some(Key {
                        cell: r.observation.state,
                        time: w.time,
                        random: w.rng.state(),
                        extra: match self.mode {
                            Mode::Prefix => &EXPECTED[r.lane][..=w.time],
                            Mode::Tail => &EXPECTED[r.lane][w.time..],
                            Mode::One => &[],
                            Mode::Direct => unreachable!(),
                        },
                    })
                },
                simulate,
            )?;
        }
        self.costs.push(cost);
        for (r, row) in requests.iter().zip(out) {
            let lane = &mut self.evidence[r.lane];
            lane.commands.push(*r.action);
            lane.replies.push(row.clone());
            lane.random = self.worlds[r.lane].rng.state();
            if row.reward == -100. {
                lane.falls.push(lane.commands.len());
            }
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct Record {
    work: Work,
    policy: Policy,
    evidence: [Evidence; 4],
    decisions: Vec<Outcome<View>>,
    scores: Vec<Continuation>,
    bits: Vec<[u64; 4]>,
}

fn run(mode: Mode, scored: bool, costs: [usize; 4]) -> Record {
    let mut world = World {
        env: CliffWalking::slippery(),
        rng: Rng::new(45),
        time: 0,
    };
    let start = world.env.reset(&mut world.rng).unwrap();
    let mut panel = Panel {
        mode,
        worlds: std::array::from_fn(|_| world.clone()),
        evidence: Default::default(),
        groups: Vec::with_capacity(4),
        costs: Vec::new(),
    };
    let inputs = [
        Input::new(start.clone(), SKILL, 0),
        Input::new(start.clone(), S, 0),
        Input::new(start.clone(), SKILL, 2),
        Input::new(start, SKILL, 2).with_remaining(NonZeroUsize::new(2).unwrap()),
    ];
    let mut options =
        Options::new(Policy::default(), GAMMA, NonZeroUsize::new(8).unwrap()).unwrap();
    let (decisions, scores): (Vec<_>, Vec<_>) = if scored {
        let mut steps = Vec::new();
        options
            .run_batch_scored(inputs, |requests, out| {
                panel.step(requests, &mut steps)?;
                for (r, row) in requests.iter().zip(steps.drain(..)) {
                    let repeat = row.reward == -100. && panel.evidence[r.lane].falls.len() > 1;
                    let score = row.reward - if repeat { 0.25 } else { 0. };
                    out.push((row, Continuation::new(score)));
                }
                Ok::<_, Error>(())
            })
            .unwrap()
            .into_iter()
            .unzip()
    } else {
        (
            options
                .run_batch(inputs, |r, out| panel.step(r, out))
                .unwrap(),
            Vec::new(),
        )
    };
    let bits = decisions
        .iter()
        .map(|d| {
            [
                d.next.reward,
                d.next.discount,
                d.info.reward_sum,
                d.next.backup(GAMMA).apply(0.75),
            ]
            .map(f64::to_bits)
        })
        .collect();
    assert_eq!(panel.costs, costs);
    Record {
        work: options.work(),
        policy: options.controller,
        evidence: panel.evidence,
        decisions,
        scores,
        bits,
    }
}

fn check(scored: bool) {
    let direct = run(Mode::Direct, scored, [4, 3, 2, 2]);
    assert_eq!(direct.work.environment_steps, 11);
    assert_eq!(direct.work.controller_queries, 12);
    assert_eq!(direct.policy.east, [true, false, false, false]);
    let stops = [
        Stop::Finished,
        Stop::Primitive,
        Stop::Finished,
        Stop::Boundary,
    ];
    let raw = [if scored { -301.5 } else { -301. }, -1., -103., -101.];
    for (i, d) in direct.decisions.iter().enumerate() {
        assert_eq!(direct.evidence[i].commands, EXPECTED[i]);
        assert_eq!(d.info.duration.get(), EXPECTED[i].len());
        assert_eq!(d.info.stop, stops[i]);
        assert_eq!(d.info.reward_sum, raw[i]);
        assert_eq!(d.next.observation.state, [24, 36, 24, 36][i]);
    }
    assert_eq!(direct.evidence[0].falls, [1, 2, 3]);
    assert!(direct.evidence[1].falls.is_empty());
    assert_eq!(direct.evidence[2].falls, [2]);
    assert_eq!(direct.evidence[3].falls, [2]);
    assert_eq!(direct.decisions[3].next.end, arbolearn::rl::End::Truncated);
    assert_eq!(direct, run(Mode::Prefix, scored, [2, 2, 2, 2]));
    assert_eq!(direct, run(Mode::Tail, scored, [4, 3, 2, 1]));
    assert_eq!(direct, run(Mode::One, scored, [2, 1, 2, 1]));
}

#[test]
fn private_memory_survives_a_temporary_match() {
    check(false);
}

#[test]
fn the_same_fall_can_have_different_repeat_penalties() {
    check(true);
}
