//! A planner can validate a mask and build the rules root from one enumeration.
use super::*;
use crate::game::HistoryTree;
use std::cell::Cell;

#[derive(Clone, Copy)]
struct Counted<'a> {
    width: usize,
    calls: &'a Cell<(usize, usize)>,
}

impl Game for Counted<'_> {
    type Action = usize;
    type Utility = f64;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<usize>) {
        let (lists, checks) = self.calls.get();
        self.calls.set((lists + 1, checks));
        out.extend(0..self.width);
    }

    fn try_play(&mut self, action: usize) -> Move<f64> {
        let (lists, checks) = self.calls.get();
        self.calls.set((lists, checks + 1));
        if action == 6 {
            return Move::Illegal;
        }
        self.play(action);
        Move::Legal
    }

    fn play(&mut self, _: usize) {
        self.width = 0;
    }

    fn outcome(&self) -> Option<f64> {
        (self.width == 0).then_some(1.)
    }
}

#[test]
fn history_checks_each_move_once_before_evaluation() {
    let calls = Cell::default();
    let game = HistoryTree::new(
        Counted {
            width: 17,
            calls: &calls,
        },
        (-1., 1.),
    );
    let obs = Discrete::new(game, [16, 1, 12]);
    let mut planner = Planner::new(Uniform, 9);
    planner.spec.exclude.push(1);
    let trees = planner.start_batch([(5, &obs)]).unwrap();
    assert_eq!(calls.get(), (1, 17));
    let out = trees[0].outcome();
    assert_eq!(out.root_node().edge_count(), 16);
    assert!(out.root_node().edge(6).is_none());
    assert_eq!(
        out.allowed_edges().map(|e| e.action).collect::<Vec<_>>(),
        [12, 16]
    );
}

#[test]
fn wide_rules_menus_keep_full_indices() {
    let calls = Cell::default();
    let width = usize::from(u16::MAX) + 2;
    let obs = Discrete::new(
        Counted {
            width,
            calls: &calls,
        },
        (0..width).collect::<Vec<_>>(),
    );
    let trees = Planner::new(Uniform, 9).start_batch([(7, &obs)]).unwrap();
    assert_eq!(calls.get(), (1, width));
    let out = trees[0].outcome();
    assert_eq!(out.root_node().edge_count(), width);
    assert!(!out.allows(6));
    assert!(out.allows(width - 1));
}

#[test]
fn a_rejected_observation_never_checks_paths_or_draws_a_seed() {
    let calls = Cell::default();
    let game = Counted {
        width: 17,
        calls: &calls,
    };
    let invalid = PlanError::Search(search::Error::InvalidActions);
    for (budget, actions, error) in [
        (None, vec![], PlanError::Unbounded),
        (Some(1), vec![], PlanError::NoAction),
        (Some(1), vec![0, 0], invalid),
        (Some(1), vec![17], invalid),
    ] {
        calls.set((0, 0));
        let mut rng = Rng::new(9);
        let mut planner = Planner::new(Uniform, 9);
        planner.spec.budget = budget;
        assert_eq!(
            planner.start(&Discrete::new(game, actions), &mut rng).err(),
            Some(error)
        );
        assert_eq!(calls.get(), (1, 0));
        assert_eq!(rng, Rng::new(9));
    }
}

#[test]
fn masked_reordered_priors_match_a_direct_search_and_allow_reopening() {
    struct Reverse;
    impl Evaluator<Counted<'_>> for Reverse {
        fn evaluate(&mut self, batch: &[&Counted<'_>], out: &mut Vec<Evaluated<usize, f64>>) {
            for state in batch {
                out.push(Evaluated {
                    value: 0.,
                    actions: (0..state.width).rev().collect(),
                    priors: (0..state.width).map(|i| 1. + (i % 3) as f32).collect(),
                });
            }
        }
    }

    let calls = Cell::default();
    let game = Counted {
        width: 17,
        calls: &calls,
    };
    let obs = Discrete::new(game, [16, 1, 12, 3, 9]);
    let mut planner = Planner::new(Reverse, 9);
    planner.spec.exclude.extend([1, 1]);
    let mut trees = planner.search_batch([(5, &obs)]).unwrap();
    let mut config = planner.config;
    config.seed ^= Rng::new(5).next_u64();
    let mut direct = Search::new(game, config);
    let mut spec = planner.spec.clone();
    spec.exclude
        .extend((0..17).filter(|i| !obs.actions.contains(i)));
    direct.begin(spec).unwrap();
    driver::single(&mut direct, &mut Reverse, 1, || false).unwrap();
    assert_eq!(trees[0].outcome().actions(), direct.outcome().actions());
    assert_eq!(
        trees[0].outcome().played_action(),
        direct.outcome().played_action()
    );
    assert!(!trees[0].outcome().allows(2));
    trees[0].begin(Spec::halving(1)).unwrap();
    assert!(trees[0].outcome().allows(2));
}

#[test]
fn chance_roots_still_load_probabilities_from_the_rules() {
    let obs = Discrete::new(Chain(1), [9, 7, 8]);
    let trees = Planner::new(Uniform, 4).start_batch([(9, &obs)]).unwrap();
    let root = trees[0].outcome().root_node();
    assert_eq!(root.kind(), search::NodeKind::Chance);
    assert_eq!(root.edge(8).unwrap().prior, 0.5);
    assert_eq!(root.edge(9).unwrap().prior, 0.);
}
