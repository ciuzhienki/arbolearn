//! Reuse pure predictions across trees within one evaluator call.
//!
//! Supply a key only when the complete decoded row is identical, including action order. The predictor must be independent of call history, randomness, batch size, and neighbors. A missing key keeps a separate row. If a batch can mix rows or draw random numbers, bypass this adapter entirely.
//!
//! For a frozen Burn game evaluator use `predict: |rows| snapshot.predict(rows)`. This adapter returns estimates only. It never handles solver proofs.

use arbolearn::{
    driver::{Evaluated, Evaluator},
    game::{Game, GeneralSum},
    rl::{
        Discrete, Policy,
        planning::{GameModel, Measured, OneStep, PlanError, Planner},
    },
    rng::Rng,
    search::{Error, Noise},
};
use std::{collections::HashMap, hash::Hash};

type Row<G> = Evaluated<<G as Game>::Action, <G as Game>::Utility>;

struct Share<F, P> {
    key: F,
    predict: P,
}

impl<G: Game, K: Hash + Eq, F, P, E> Evaluator<G> for Share<F, P>
where
    F: Fn(&G) -> Option<K>,
    P: FnMut(&[&G]) -> Result<Vec<Row<G>>, E>,
{
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Row<G>>) {
        let mut index = HashMap::new();
        let mut inputs = Vec::new();
        let mut slots = Vec::with_capacity(batch.len());
        for &state in batch {
            let slot =
                (self.key)(state).map_or(inputs.len(), |k| *index.entry(k).or_insert(inputs.len()));
            if slot == inputs.len() {
                inputs.push(state);
            }
            slots.push(slot);
        }
        if inputs.is_empty() {
            return;
        }
        // No partial batch on error. The driver reports EvaluationCount.
        if let Ok(rows) = (self.predict)(&inputs)
            && rows.len() == inputs.len()
        {
            if inputs.len() == batch.len() {
                out.extend(rows);
            } else {
                out.extend(slots.into_iter().map(|i| rows[i].clone()));
            }
        }
    }
}

// Two contracts differ in immediate payments and discount, yet can leave player one the same reply. Action two settles without asking for a reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Deal {
    Offer(bool),
    Reply(u8),
    Paid(u8),
}

use Deal::*;

impl Game for Deal {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        u8::from(matches!(self, Reply(_)))
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self {
            Offer(_) => out.extend([0, 1, 2]),
            Reply(a) => out.extend([4 + *a, 3]),
            Paid(_) => {}
        }
    }

    fn play(&mut self, a: u8) {
        *self = match self {
            Offer(_) if a < 2 => Reply(a),
            _ => Paid(a),
        }
    }

    fn outcome(&self) -> Option<Self::Utility> {
        if let Paid(a) = *self {
            Some(GeneralSum([a as f64, 6. - a as f64]))
        } else {
            None
        }
    }

    fn reward(&self, _: u8) -> (Self::Utility, f64) {
        match self {
            Offer(false) => (GeneralSum([1., 0.]), 1.),
            Offer(true) => (GeneralSum([0., 3.]), 0.5),
            _ => (GeneralSum([0., 0.]), 1.),
        }
    }
}

fn predict(batch: &[&Deal]) -> Result<Vec<Row<Deal>>, ()> {
    batch
        .iter()
        .map(|s| {
            if s.outcome().is_some() {
                return Err(());
            }
            let mut actions = Vec::new();
            s.legal_actions(&mut actions);
            Ok(Evaluated {
                value: match s {
                    Reply(a) => GeneralSum([4., 2. + f64::from(*a)]),
                    _ => GeneralSum([0.; 2]),
                },
                priors: actions.iter().map(|&a| f32::from(a) + 1.).collect(),
                actions,
            })
        })
        .collect()
}

fn key(s: &Deal) -> Option<u8> {
    if let Reply(a) = *s { Some(a) } else { None }
}

fn roots() -> [Discrete<Deal, u8>; 3] {
    [
        Discrete::new(Offer(false), [1, 2, 0]),
        Discrete::new(Offer(true), [0, 1]),
        Discrete::new(Offer(false), [0, 1]),
    ]
}

#[test]
fn only_live_replies_share() {
    let states = roots();
    let run = |enabled: bool, limit| {
        let mut log = Vec::new();
        let mut model = Measured::new(GameModel::new(Share {
            key: |s: &Deal| key(s).filter(|_| enabled),
            predict: |states: &[&Deal]| {
                log.extend(states.iter().copied().copied());
                predict(states)
            },
        }));
        let q = OneStep::new(&mut model)
            .with_batch_limit(limit)
            .values(&states.each_ref())
            .unwrap();
        (q, model.counts(), log)
    };
    let (q, requests, inputs) = run(true, usize::MAX);
    assert_eq!((requests.initial_rows, requests.recurrent_rows), (3, 7));
    assert_eq!(
        inputs,
        [Offer(false), Offer(true), Offer(false), Reply(1), Reply(0)]
    );
    assert_eq!(
        q[0].values,
        [
            (1, GeneralSum([5., 3.])),
            (2, GeneralSum([3., 4.])),
            (0, GeneralSum([5., 2.]))
        ]
    );
    assert_eq!(q[1].values[0], (0, GeneralSum([2., 4.])));
    assert_eq!(
        q.iter().map(|r| r.greedy()).collect::<Vec<_>>(),
        [Some(1), Some(0), Some(0)]
    );
    for (enabled, limit) in [(false, usize::MAX), (true, 1)] {
        let (expected, counts, log) = run(enabled, limit);
        assert_eq!(counts.recurrent_rows, 7);
        assert_eq!(log.len(), 9);
        assert_eq!(q, expected);
    }
}

#[test]
fn independent_noisy_trees() {
    let states = roots();
    let run = |enabled: bool| {
        let mut calls = 0;
        let evaluator = Share {
            key: |s: &Deal| key(s).filter(|_| enabled),
            predict: |states: &[&Deal]| {
                calls += states.len();
                predict(states)
            },
        };
        let mut planner = Planner::new(GameModel::new(evaluator), 24);
        planner.spec.noise = Noise::Drawn;
        let mut search = planner.recurrent();
        let stats = search
            .inspect(
                [(13, &states[0]), (29, &states[1]), (41, &states[2])],
                |_, o| (o.actions(), o.played_action(), o.training_targets()),
            )
            .unwrap();
        let mut rng = Rng::new(43);
        let play = search.act(&states[0], &mut rng).unwrap();
        ((stats, play, rng), calls)
    };
    let (actual, shared) = run(true);
    let (expected, plain) = run(false);
    assert_eq!(actual, expected);
    assert!(shared < plain, "{shared} vs {plain}");
}

#[test]
fn incomplete_results_never_escape() {
    let batch = [&Reply(0), &Reply(0), &Reply(1)];
    let mut call = 0;
    let mut evaluator = Share {
        key,
        predict: |states: &[&Deal]| {
            call += 1;
            match call {
                1 => Err(()),
                2 => predict(&states[..1]),
                3 => predict(&batch),
                _ => predict(states),
            }
        },
    };
    let mut out = Vec::new();
    for _ in 0..3 {
        evaluator.evaluate(&batch, &mut out);
        assert!(out.is_empty());
    }
    evaluator.evaluate(&batch, &mut out);
    assert_eq!(out, predict(&batch).unwrap());
    // A bad key can return the wrong menu. Equal menus alone cannot catch a bad value, so complete prediction equality remains the caller's job.
    let mut bad = GameModel::new(Share {
        key: |_: &Deal| Some(()),
        predict,
    });
    assert_eq!(
        OneStep::new(&mut bad).values(&[&roots()[0]]),
        Err(PlanError::Search(Error::InvalidActions))
    );
}
