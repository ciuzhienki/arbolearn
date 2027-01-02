//! Every handle returned by a user model has a matching release even on early exits.

use super::*;
use std::rc::Rc;

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum Case {
    Valid,
    BadRoot,
    ManyRoots,
    FewRoots,
    BadChild,
    ManyChildren,
    FewChildren,
    RootPanic,
    ChildPanic,
    ChanceTooWide,
    ChanceRoot,
    LateWideDecision,
    UnrepresentableRoot,
    UnrepresentableChild,
}

struct Pool {
    case: Case,
    issued: usize,
    released: Vec<usize>,
}

type Node = Prediction<Rc<usize>, usize, f64>;

impl Pool {
    fn next(&mut self, root: bool) -> Node {
        let handle = Rc::new(self.issued);
        self.issued += 1;
        if (root && self.case == Case::ChanceRoot) || (!root && self.case == Case::ChanceTooWide) {
            return Prediction::Chance {
                handle,
                value: 1.,
                outcomes: vec![(0, 1.), (if root { 1 } else { 2 }, 1.)],
            };
        }
        let bad = self.case == if root { Case::BadRoot } else { Case::BadChild };
        let wide = self.case == Case::LateWideDecision && *handle == 2;
        Prediction::Decision {
            handle,
            value: if matches!(
                (root, self.case),
                (true, Case::UnrepresentableRoot) | (false, Case::UnrepresentableChild)
            ) {
                2. * f64::from(f32::MAX)
            } else {
                0.
            },
            player: 0,
            actions: vec![0, usize::from(!bad) + usize::from(wide)],
            priors: vec![1., 1.],
        }
    }
}

impl Model<(), usize> for Pool {
    type Handle = Rc<usize>;
    type Utility = f64;
    fn initial(&mut self, obs: &[&Discrete<(), usize>], out: &mut Vec<Node>) {
        assert!(out.is_empty());
        let n = obs.len() + usize::from(self.case == Case::ManyRoots)
            - usize::from(self.case == Case::FewRoots);
        out.extend((0..n).map(|_| self.next(true)));
        assert_ne!(self.case, Case::RootPanic);
    }
    fn release(&mut self, handle: Rc<usize>) {
        assert_eq!(Rc::strong_count(&handle), 1);
        self.released.push(*handle);
    }
    fn incomplete_batch(&self) -> PlanError {
        PlanError::Model
    }
}

impl Evaluator<Rc<usize>, usize, f64> for Pool {
    fn evaluate(
        &mut self,
        inputs: &[&Input<Rc<usize>, usize>],
        out: &mut Vec<Transition<Rc<usize>, usize, f64>>,
    ) {
        assert!(out.is_empty());
        let n = inputs.len() + usize::from(self.case == Case::ManyChildren)
            - usize::from(self.case == Case::FewChildren);
        out.extend((0..n).map(|_| Transition {
            child: self.next(false),
            reward: 1.,
            discount: 0.5,
        }));
        assert_ne!(self.case, Case::ChildPanic);
    }
}

#[test]
fn release_all_outputs_once_and_do_not_advance_random_streams_on_failure() {
    use Case::*;
    for case in [
        Valid,
        BadRoot,
        ManyRoots,
        FewRoots,
        BadChild,
        ManyChildren,
        FewChildren,
        RootPanic,
        ChildPanic,
        ChanceTooWide,
        ChanceRoot,
        LateWideDecision,
        UnrepresentableRoot,
        UnrepresentableChild,
    ] {
        let pool = Pool {
            case,
            issued: 0,
            released: Vec::new(),
        };
        let config = Config {
            budget: 9,
            gumbel_scale: 0.7,
            ..Config::default()
        };
        let mut planner = ModelPlanner::new(pool, NonZeroUsize::new(2).unwrap(), config);
        if matches!(case, UnrepresentableRoot | UnrepresentableChild) {
            planner = planner.with_precision(TreePrecision::F32Compensated);
        }
        planner.play = Play::Improved;
        let observation = Discrete::new((), [0, 1]);
        let mut rng = Rng::new(31);
        let before = rng.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            planner.act(&observation, &mut rng)
        }));
        match case {
            Valid => assert!(result.unwrap().is_ok()),
            RootPanic | ChildPanic => assert!(result.is_err()),
            ManyRoots | FewRoots | ManyChildren | FewChildren => {
                assert_eq!(result.unwrap(), Err(CallbackError::Model(PlanError::Model)));
            }
            ChanceRoot => assert_eq!(
                result.unwrap(),
                Err(CallbackError::Search(Error::Root { row: 0 }))
            ),
            LateWideDecision => {
                assert_eq!(planner.model.issued, 3);
                assert_eq!(
                    result.unwrap(),
                    Err(CallbackError::Model(PlanError::Search(
                        arbolearn::search::Error::InvalidActions
                    )))
                );
            }
            UnrepresentableRoot => {
                assert_eq!(planner.model.issued, 1);
                assert_eq!(
                    result.unwrap(),
                    Err(CallbackError::Search(Error::Model { state: 0 }))
                );
            }
            UnrepresentableChild => {
                assert_eq!(planner.model.issued, 2);
                assert_eq!(
                    result.unwrap(),
                    Err(CallbackError::Search(Error::Transition { row: 0 }))
                );
            }
            BadRoot | BadChild | ChanceTooWide => {
                assert!(matches!(
                    result.unwrap(),
                    Err(CallbackError::Model(PlanError::Search(_)))
                ));
            }
        }
        assert_eq!(rng == before, case != Valid);
        let pool = &mut planner.model;
        pool.released.sort_unstable();
        assert_eq!(pool.released, (0..pool.issued).collect::<Vec<_>>());
    }
}

#[test]
fn enumeration_retires_handles_even_if_identity_panics_or_the_state_limit_is_hit() {
    for case in [
        Case::Valid,
        Case::FewChildren,
        Case::ManyChildren,
        Case::ChildPanic,
    ] {
        let pool = Pool {
            case,
            issued: 0,
            released: vec![],
        };
        let mut planner = ModelPlanner::new(pool, NonZeroUsize::new(2).unwrap(), Config::default());
        let obs = Discrete::new((), [0, 1]);
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            planner.materialize(&[&obs], 1, NonZeroUsize::new(2).unwrap(), |_| 0)
        }));
        match case {
            Case::Valid => assert_eq!(run.unwrap().unwrap().states(), 1),
            Case::ChildPanic => assert!(run.is_err()),
            _ => assert!(run.unwrap().is_err()),
        }
        let compact = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            planner.materialize_f32(&[&obs], 1, NonZeroUsize::new(2).unwrap(), |_| 0)
        }));
        match case {
            Case::Valid => assert_eq!(compact.unwrap().unwrap().states(), 1),
            Case::ChildPanic => assert!(compact.is_err()),
            _ => assert!(compact.unwrap().is_err()),
        }
        if case == Case::Valid {
            let err = planner
                .materialize(&[&obs], 1, NonZeroUsize::MIN, Rc::clone)
                .unwrap_err();
            assert_eq!(
                err,
                arbolearn_device::MaterializeError::Limit { max_states: 1 }
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let calls = std::cell::Cell::new(0);
                    let _ = planner.materialize(&[&obs], 5, NonZeroUsize::MIN, |h| {
                        calls.set(calls.get() + 1);
                        assert_eq!(calls.get(), 1);
                        h.clone()
                    });
                }))
                .is_err()
            );
        }
        let pool = &mut planner.model;
        pool.released.sort_unstable();
        assert_eq!(pool.released, (0..pool.issued).collect::<Vec<_>>());
    }
}

#[test]
fn revaluation_releases_handles_before_readout_even_on_incomplete_coverage() {
    use arbolearn::rl::control::Scorer;
    let config = Config {
        budget: 16,
        ..Config::default()
    };
    let pool = Pool {
        case: Case::Valid,
        issued: 0,
        released: Vec::new(),
    };
    let mut planner = ModelPlanner::new(pool, NonZeroUsize::new(2).unwrap(), config);
    let obs = Discrete::new((), [1, 0]);
    let rules = arbolearn::root::TreePolicy::PREDICTED.with_trace_decay(f64::NAN);
    assert_eq!(
        planner
            .revalued(rules.interior, 7)
            .scores(&[&obs])
            .unwrap_err(),
        CallbackError::Search(Error::Config)
    );
    let mut policy = planner.with_tree_policy(rules);
    assert_eq!(
        policy.act(&obs, &mut Rng::new(7)).unwrap_err(),
        CallbackError::Search(Error::Config)
    );
    assert_eq!(
        policy
            .evaluate_actions(&[ActionQuery {
                seed: 5,
                observation: &obs,
                action: None
            }])
            .unwrap_err(),
        CallbackError::Search(Error::Config)
    );
    let mut planner = policy.inner;
    assert_eq!(planner.model.issued, 0);
    let mut trees = planner.search_forest([(7, &obs), (3, &obs)]).unwrap();
    assert!(planner.model.issued > 2);
    assert_eq!(planner.model.issued, planner.model.released.len());
    planner.config.budget = 1;
    assert_eq!(
        planner
            .revalued(Rule::GREEDY, 7)
            .scores(&[&obs])
            .unwrap_err(),
        CallbackError::Search(Error::Root { row: 0 })
    );
    let pool = &mut planner.model;
    pool.released.sort_unstable();
    assert_eq!(pool.released, (0..pool.issued).collect::<Vec<_>>());
    drop(planner);
    assert!(
        trees
            .revalue(0, Rule::GREEDY)
            .unwrap()
            .scores
            .iter()
            .all(|v| (1.0..2.0).contains(v))
    );
}
