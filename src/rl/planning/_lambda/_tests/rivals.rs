//! The same two-action search with latent predictions and bounded game rules.

use super::*;
use crate::driver::{self, Evaluated};
use crate::game::Game;
use crate::rl::planning::GameModel;
use crate::root::{Rule, TreePolicy, TreeRule};
use crate::search::{Environment, NodeKind, Outcome, Search, Statistics};
use crate::utility::Backup;

#[derive(Clone, Copy)]
enum Rivals {
    Root {
        payoff: f64,
        step: Backup<f64>,
        prediction: f64,
    },
    Live(f64),
    End,
}

impl Rivals {
    fn value(self) -> f64 {
        match self {
            Self::Root { payoff, .. } => payoff,
            Self::Live(v) => v,
            Self::End => 0.,
        }
    }
}

impl Game for Rivals {
    type Action = u8;
    type Utility = f64;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self {
            Self::Root { .. } => out.extend([0, 1]),
            Self::Live(_) => out.push(0),
            Self::End => {}
        }
    }
    fn play(&mut self, action: u8) {
        *self = match (*self, action) {
            (Self::Root { prediction, .. }, 1) => Self::Live(prediction),
            _ => Self::End,
        };
    }
    fn outcome(&self) -> Option<f64> {
        matches!(self, Self::End).then_some(0.)
    }
    fn reward(&self, action: u8) -> (f64, f64) {
        match (*self, action) {
            (Self::Root { step, .. }, 1) => (step.reward, step.discount),
            _ => (self.value(), 0.),
        }
    }
    fn utility_range(&self) -> Option<(f64, f64)> {
        Some((-2., 2.))
    }
}

struct Estimates(usize);

impl driver::Evaluator<Rivals> for Estimates {
    fn evaluate(&mut self, batch: &[&Rivals], out: &mut Vec<Evaluated<u8, f64>>) {
        self.0 += batch.len();
        for state in batch {
            let mut actions = Vec::new();
            state.legal_actions(&mut actions);
            out.push(Evaluated {
                value: state.value(),
                priors: vec![1.; actions.len()],
                actions,
            });
        }
    }
}

fn check<G: Environment<Action = u8, Utility = f64>>(
    out: Outcome<'_, G>,
    step: Backup<f64>,
    payoff: f64,
) {
    let root = out.root_node();
    let first = root.edge(0).unwrap();
    let live = root.edge(1).unwrap();
    assert_eq!(first.child.unwrap().kind(), NodeKind::Terminal);
    assert_eq!(live.child.unwrap().kind(), NodeKind::Decision(0));
    assert_eq!(live.backup(), Some(step));
    assert_eq!(first.value(), Some(payoff));
    assert_eq!(live.value(), Some(payoff));
    assert_eq!(out.played_action(), Some(0));
    assert_eq!(out.policy_value(), Some(payoff));
    if out.proof().is_none() {
        assert_eq!(out.improved_policy(), [(0, 0.5), (1, 0.5)]);
    } else {
        // The immediate payoff has the shorter proof. Readouts based
        // only on the two Q values must still see the tie below.
        assert_eq!(out.improved_policy(), [(0, 1.), (1, 0.)]);
    }
    for (rule, policy) in [
        (Rule::Argmax, [(0, 1.), (1, 0.)]),
        (Rule::GREEDY, [(0, 0.5), (1, 0.5)]),
    ] {
        let direct = out.targets_with(rule).unwrap();
        assert_eq!(direct.policy, policy);
        assert_eq!(direct.value, Some(payoff));
        let replay = TreePolicy::new(TreeRule::default(), rule);
        assert_eq!(out.tree_targets(replay).unwrap(), direct);
    }
    let full = TreeRule::default();
    let rows = out.revalue_many([full, full.with_trace_decay(0.)]).unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row.values, [payoff; 2]);
    }
    let explained = out
        .explain(&(), |_, edge| {
            Ok::<_, ()>(((), edge.child.unwrap().value().unwrap()))
        })
        .unwrap();
    assert_eq!(explained.len(), 2);
    for row in explained {
        assert_eq!([row.q, row.reference, row.greedy], [payoff; 3]);
    }
}

#[test]
fn lambda_preserves_root_ties_across_expansion_reuse_and_readout() {
    // A split multiply and add rounds up the corrected reward in the
    // first case and the value of the live edge in the second.
    for (lambda, reward, discount, prediction, corrected, payoff) in [
        (0.5, 0.3, 0.9, 0.6, 0.57, 0.84),
        (0.5, 0.1, 0.9, 0.4, 0.28, 0.46),
        (0.2, -1., 1., 1., -0.2, 0.),
    ] {
        let game = |step| Rivals::Root {
            payoff,
            step,
            prediction,
        };
        let raw = Backup { reward, discount };
        let expected = Backup {
            reward: corrected,
            discount: lambda * discount,
        };
        let spec = |statistics| Spec {
            statistics,
            noise: Noise::Zero,
            ..Spec::halving(2)
        };

        // Unbounded model search uses the fast decision sum. The first
        // two visits expand both actions. Two more reach the final reward.
        let obs = Discrete::new(game(raw), [0, 1]);
        let mut model = LambdaModel::new(GameModel::new(Estimates(0)), lambda).unwrap();
        let q = OneStep::new(&mut model).values(&[&obs]).unwrap();
        assert_eq!(q[0].values, [(0, payoff), (1, payoff)]);
        let mut roots = Vec::new();
        model.initial(&[&obs], &mut roots);
        let mut tree = ModelSearch::new(&roots[0], Config::default()).unwrap();
        let before = model.inner.evaluator.0;
        for (statistics, visits, nodes) in [
            (Statistics::Reset, 1, 3),
            (Statistics::Keep, 2, 4),
            (Statistics::Reset, 1, 4),
        ] {
            tree.begin(spec(statistics)).unwrap();
            model::single(&mut tree, &mut model, 2, || false).unwrap();
            assert_eq!(model.inner.evaluator.0, before + 1);
            let out = tree.outcome();
            assert_eq!(out.node_count(), nodes);
            for action in [0, 1] {
                assert_eq!(out.action_visits(action), Some((visits, 1)));
            }
            check(out, expected, payoff);
        }

        // Bounds force the general backup. The second search proves
        // the live continuation and must retain the exact same tie.
        let mut rules = Search::new(game(expected), Config::default());
        let mut evaluator = Estimates(0);
        for statistics in [Statistics::Reset, Statistics::Keep] {
            rules.begin(spec(statistics)).unwrap();
            driver::single(&mut rules, &mut evaluator, 1, || false).unwrap();
            let out = rules.outcome();
            let detail = out.value_breakdown(1, 0, |g| Some(g.value())).unwrap();
            assert_eq!(detail.reference, payoff);
            if statistics == Statistics::Reset {
                assert_eq!(out.proof(), None);
                assert_eq!(out.action_visits(0), Some((1, 1)));
                assert_eq!(out.action_visits(1), Some((1, 1)));
            } else {
                assert_eq!(out.proof(), Some(1));
                assert_eq!(out.action_bounds(1, 0), Some((payoff, payoff)));
                assert_eq!(out.bounds(), Some((payoff, payoff)));
            }
            check(out, expected, payoff);
        }
    }
}
