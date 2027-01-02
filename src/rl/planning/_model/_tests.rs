mod _readout;

use super::*;
use crate::model::{Evaluator, Input, Transition};
use crate::rl::planning::Play;
use crate::rl::{BatchError, reanalyze};
use crate::search::Noise;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Fault {
    #[default]
    None,
    ExtraRoot,
    InvalidRoot,
    WrongKind,
    InvalidChance,
    Terminal,
    InvalidTerminal,
    PanicRoot,
    LatePanic,
    LateExtra,
    MissingChild,
    ExtraChild,
    InvalidChild,
    PanicChild,
}

#[derive(Default)]
struct Pool {
    fault: Fault,
    next: u32,
    live: HashSet<u32>,
    initial_batches: Vec<usize>,
    widest: usize,
}

type Output = Prediction<u32, u8, f64>;

impl Pool {
    fn create(&mut self) -> Output {
        self.next += 1;
        assert!(self.live.insert(self.next));
        Output::Decision {
            handle: self.next,
            player: 0,
            value: 1.0,
            actions: vec![1, 2, 3],
            priors: vec![1.0, 2.0, 3.0],
        }
    }
}

impl Model<(), u8> for Pool {
    type Handle = u32;
    type Utility = f64;
    fn initial(&mut self, observations: &[&Discrete<(), u8>], out: &mut Vec<Output>) {
        assert!(out.is_empty());
        self.initial_batches.push(observations.len());
        for _ in observations {
            out.push(match self.fault {
                Fault::Terminal => Output::Terminal(0.),
                Fault::InvalidTerminal => Output::Terminal(f64::NAN),
                _ => self.create(),
            });
        }
        match self.fault {
            Fault::ExtraRoot => out.push(self.create()),
            Fault::InvalidRoot => {
                if let Output::Decision { value, .. } = out.last_mut().unwrap() {
                    *value = f64::NAN;
                }
            }
            Fault::WrongKind | Fault::InvalidChance => {
                if let Some(Output::Decision { handle, .. }) = out.last() {
                    let handle = *handle;
                    let mass = if self.fault == Fault::InvalidChance {
                        0.
                    } else {
                        1.
                    };
                    *out.last_mut().unwrap() = Output::Chance {
                        handle,
                        value: 0.0,
                        outcomes: vec![(1, mass)],
                    };
                }
            }
            Fault::PanicRoot => panic!("initial inference"),
            Fault::LatePanic if self.initial_batches.len() > 1 => panic!("second group"),
            Fault::LateExtra if self.initial_batches.len() > 1 => out.push(self.create()),
            _ => {}
        }
    }

    fn release(&mut self, handle: u32) {
        assert!(self.live.remove(&handle), "duplicate release of {handle}");
    }
}

impl Evaluator<u32, u8, f64> for Pool {
    fn evaluate(&mut self, inputs: &[&Input<u32, u8>], out: &mut Vec<Transition<u32, u8, f64>>) {
        self.widest = self.widest.max(inputs.len());
        for input in inputs {
            assert!(self.live.contains(&input.parent));
            out.push(Transition {
                reward: f64::from(input.action),
                discount: 0.5,
                child: self.create(),
            });
        }
        match self.fault {
            Fault::MissingChild => {
                // Release a prediction we did not submit.
                if let Output::Decision { handle, .. } = out.pop().unwrap().child {
                    self.release(handle);
                }
            }
            Fault::ExtraChild => out.push(Transition {
                reward: 0.0,
                discount: 0.0,
                child: self.create(),
            }),
            Fault::InvalidChild => out.last_mut().unwrap().discount = -1.0,
            Fault::PanicChild => panic!("recurrent inference"),
            _ => {}
        }
    }
}

#[test]
fn shared_initial_and_recurrent_inference_matches_independent_search() {
    let batch = [
        Discrete::new((), [3, 1]),
        Discrete::new((), [2]),
        Discrete::new((), [1, 2, 3]),
    ];
    for play in [Play::Recommended, Play::Improved] {
        let mut planner = Planner::new(Pool::default(), 17);
        planner.play = play;
        planner.packet = 2;
        let inputs = batch
            .iter()
            .enumerate()
            .map(|(i, obs)| (51 + i as u64, obs));
        let labels = reanalyze(&mut planner.recurrent(), inputs.clone()).unwrap();
        assert_eq!(planner.evaluator.initial_batches, [3]);
        assert!(planner.evaluator.widest > 1);
        assert!(planner.evaluator.live.is_empty());
        for limit in 0..=3 {
            let mut bounded = Planner::new(Pool::default(), 17).with_batch_limit(limit);
            bounded.play = play;
            bounded.packet = 2;
            let mut bounded = bounded.map_evaluator(std::convert::identity);
            let actual = reanalyze(&mut bounded.recurrent(), inputs.clone()).unwrap();
            assert_eq!(actual, labels);
            let states = batch.each_ref();
            let values = bounded.one_step().values(&states).unwrap();
            assert_eq!(values[0].greedy(), Some(3));
            let expected = states
                .chunks(limit.max(1))
                .map(<[_]>::len)
                .collect::<Vec<_>>();
            assert_eq!(bounded.evaluator.initial_batches, expected.repeat(2));
            assert!(bounded.evaluator.widest <= limit.max(1));
            assert!(bounded.evaluator.live.is_empty());
        }
        for ((seed, obs), label) in inputs.zip(labels) {
            let single = planner.recurrent().act(obs, &mut Rng::new(seed)).unwrap();
            assert!(planner.evaluator.live.is_empty());
            assert_eq!(label, single);
            assert!(obs.actions.contains(&label.action));
            assert!(label.info.value.unwrap().is_finite());
            assert_eq!(label.info.policy.len(), obs.actions.len());
            assert!(
                label
                    .info
                    .policy
                    .iter()
                    .all(|(a, _)| obs.actions.contains(a))
            );
            assert!((label.info.policy.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn every_transferred_handle_is_retired_after_validation_failure_or_panic() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let root = Discrete::new((), [1, 2]);
    for fault in [
        Fault::ExtraRoot,
        Fault::InvalidRoot,
        Fault::WrongKind,
        Fault::PanicRoot,
        Fault::MissingChild,
        Fault::ExtraChild,
        Fault::InvalidChild,
        Fault::PanicChild,
    ] {
        let mut planner = Planner::new(
            Pool {
                fault,
                ..Default::default()
            },
            8,
        );
        let short = catch_unwind(AssertUnwindSafe(|| {
            crate::rl::planning::OneStep::new(&mut planner.evaluator)
                .with_batch_limit(0)
                .values(&[&root, &root])
        }));
        if matches!(fault, Fault::PanicRoot | Fault::PanicChild) {
            assert!(short.is_err());
        } else {
            assert!(short.unwrap().is_err());
        }
        assert!(planner.evaluator.live.is_empty());
        assert!(planner.evaluator.widest <= 1);
        let returns =
            crate::rl::returns::ReturnFit::<f64>::new(std::num::NonZeroUsize::new(2).unwrap())
                .freeze();
        for (use_plan, cap) in [(false, false), (true, false), (true, true)] {
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut search = planner.recurrent();
                if use_plan {
                    search = search.with_return_plan(&returns);
                }
                if cap {
                    search = search.with_decision_horizon(NonZeroU32::MIN);
                }
                reanalyze(&mut search, [(1, &root), (2, &root), (3, &root)])
            }));
            if matches!(fault, Fault::PanicRoot | Fault::PanicChild) {
                assert!(result.is_err());
            } else {
                assert!(
                    matches!(result.unwrap(), Err(BatchError::Policy(_))),
                    "{fault:?}"
                );
            }
            assert!(planner.evaluator.live.is_empty(), "{fault:?}");
        }
        planner.evaluator.fault = Fault::None;
        planner.recurrent().act(&root, &mut Rng::new(17)).unwrap();
        assert!(planner.evaluator.live.is_empty());
    }
}

#[test]
fn one_step_and_search_validate_nondecision_roots_before_reporting_no_action() {
    let obs = Discrete::new((), [1, 2]);
    for (fault, expected) in [
        (Fault::Terminal, PlanError::NoAction),
        (Fault::WrongKind, PlanError::NoAction),
        (
            Fault::InvalidTerminal,
            PlanError::Search(Error::NonFiniteValue),
        ),
        (
            Fault::InvalidChance,
            PlanError::Search(Error::InvalidProbability),
        ),
    ] {
        let mut planner = Planner::new(
            Pool {
                fault,
                ..Pool::default()
            },
            3,
        );
        assert_eq!(planner.one_step().values(&[&obs]), Err(expected));
        assert!(planner.evaluator.live.is_empty());
        let mut rng = Rng::new(7);
        assert_eq!(planner.recurrent().act(&obs, &mut rng), Err(expected));
        assert_eq!(rng, Rng::new(7));
        assert!(planner.evaluator.live.is_empty());
    }
}

#[test]
fn root_action_constraints_and_budgets_apply_before_a_real_step() {
    let mut planner = Planner::new(Pool::default(), 5);
    planner.spec.noise = Noise::Zero;
    let mut rng = Rng::new(3);
    assert_eq!(
        planner.recurrent().act(&Discrete::new((), []), &mut rng),
        Err(PlanError::NoAction)
    );
    assert!(planner.evaluator.initial_batches.is_empty());
    for actions in [vec![4], vec![1, 1]] {
        assert_eq!(
            planner
                .recurrent()
                .act(&Discrete::new((), actions), &mut rng),
            Err(PlanError::Search(Error::InvalidActions))
        );
        assert!(planner.evaluator.live.is_empty());
    }
    let obs = Discrete::new((), [1, 3]);
    planner.spec.exclude = vec![3];
    assert_eq!(planner.recurrent().act(&obs, &mut rng).unwrap().action, 1);
    planner.spec.exclude.push(1);
    assert_eq!(
        planner.recurrent().act(&obs, &mut rng),
        Err(PlanError::NoAction)
    );
    planner.spec.budget = None;
    assert_eq!(
        planner.recurrent().act(&obs, &mut rng),
        Err(PlanError::Unbounded)
    );
    assert!(planner.evaluator.live.is_empty());
}

#[test]
fn a_rolling_horizon_limits_each_tree_to_its_first_predictions() {
    let batch = [Discrete::new((), [3, 1]), Discrete::new((), [1, 2, 3])];
    let mut planner = Planner::new(Pool::default(), 64);
    planner.packet = 4;
    planner.spec.noise = Noise::Zero;
    let mut reference = None;
    for iteration in 1..=4 {
        let mut search = planner.recurrent();
        search = if iteration % 2 == 0 {
            search.with_decision_horizon(NonZeroU32::MIN)
        } else {
            search.with_horizon(NonZeroU32::MIN)
        };
        let labels = reanalyze(&mut search, [(25, &batch[0]), (77, &batch[1])]).unwrap();
        assert_eq!(labels[0].action, 3);
        assert_eq!(labels[1].action, 3);
        if let Some(first) = &reference {
            assert_eq!(&labels, first);
        } else {
            reference = Some(labels);
        }
        assert_eq!(planner.evaluator.next, 7 * iteration);
        assert!(planner.evaluator.live.is_empty());
    }
}

#[test]
fn incomplete_second_initial_call_retires_both_chunks() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let root = Discrete::new((), [1, 2]);
    for fault in [Fault::LatePanic, Fault::LateExtra] {
        for sweep in [true, false] {
            let mut planner = Planner::new(
                Pool {
                    fault,
                    ..Pool::default()
                },
                8,
            )
            .with_batch_limit(2);
            let result = catch_unwind(AssertUnwindSafe(|| {
                if sweep {
                    planner.one_step().values(&[&root; 3]).map(drop)
                } else {
                    planner
                        .recurrent()
                        .inspect([(0, &root); 3], |_, _| ())
                        .map(drop)
                }
            }));
            if fault == Fault::LatePanic {
                assert!(result.is_err());
            } else {
                assert_eq!(
                    result.unwrap(),
                    Err(PlanError::Search(Error::EvaluationCount))
                );
            }
            assert!(planner.evaluator.live.is_empty());
            assert_eq!(planner.evaluator.initial_batches, [2, 1]);
            assert_eq!(planner.evaluator.widest, 0);
        }
    }
}
