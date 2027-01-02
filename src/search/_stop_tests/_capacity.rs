//! Winning every Gumbel tie only suffices if the leader can take its visits.

use super::run;
use crate::_testing::Uniform;
use crate::alloc::Sigma;
use crate::game::{Game, Step, ZeroSum};
use crate::search::{Config, Noise, RootPolicy, Search, Spec, StopReason, Transform};

#[derive(Clone, Copy)]
enum Fork {
    Shared,
    Earlier(Step<ZeroSum>),
    Joined(Option<Step<ZeroSum>>),
    Limited,
    Replies(u8, Option<Step<ZeroSum>>),
    End,
}

impl Game for Fork {
    type Action = u8;
    type Utility = ZeroSum;
    const ACYCLIC_KEYS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match *self {
            Self::End => {}
            Self::Replies(width, _) => out.extend(0..width),
            _ => out.extend([0, 1]),
        }
    }

    fn play(&mut self, action: u8) {
        *self = match *self {
            Self::Shared => Self::Replies(1, (action == 1).then_some(Step::Illegal)),
            Self::Earlier(last) => Self::Joined((action == 1).then_some(last)),
            Self::Joined(last) if action == 1 => Self::Replies(2, last),
            Self::Limited if action == 0 => Self::Replies(2, None),
            _ => Self::End,
        };
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        if let Self::Replies(width, Some(last)) = *self {
            if action + 1 < width {
                return Step::Illegal;
            }
            if last != Step::Legal {
                return last;
            }
        }
        self.play(action);
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        matches!(self, Self::End).then_some(ZeroSum(0.))
    }

    fn key(&self) -> Option<u128> {
        match self {
            Self::Replies(1, _) => Some(1),
            Self::Joined(_) => Some(2),
            _ => None,
        }
    }
}

// With equal priors and the first two draws of seed zero, edge 1
// always wins the score comparison. Edge 0 routes first in a packet.
fn config(stop_when_decided: bool) -> Config {
    Config {
        transform: Transform::Gumbel,
        sigma: Sigma {
            c_scale: 0.,
            ..Sigma::DEFAULT
        },
        catch_up_limit: Some(0),
        stop_when_decided,
        ..Config::default()
    }
}

#[test]
fn a_shared_terminal_reply_can_be_illegal_for_the_leader() {
    for stop in [false, true] {
        let mut tree = Search::new(Fork::Shared, config(stop));
        tree.begin(Spec::halving(4)).unwrap();
        // Edge 1 evaluates the shared node. Edge 0 opens its sole reply.
        // At [1, 1] the leader has no legal continuation on its own path.
        run(&mut tree, 1, &mut Uniform);
        assert_eq!(tree.root_new, [3, 1]);
        assert_eq!(tree.outcome().played_action(), Some(0));
    }
}

#[test]
fn after_advance_check_the_current_history_even_below_an_unshared_edge() {
    for last in [Step::Illegal, Step::Legal, Step::Terminal(ZeroSum(0.))] {
        for stop in [false, true] {
            let mut tree = Search::new(
                Fork::Earlier(last),
                Config {
                    search_single_action: true,
                    ..config(stop)
                },
            );
            // Open both replies through history 0, then reach the same
            // parent through history 1. Only the parent has a key.
            tree.begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                exclude: vec![1],
                ..Spec::halving(7)
            })
            .unwrap();
            run(&mut tree, 1, &mut Uniform);
            tree.advance(1).unwrap();
            let child = tree.store.node(tree.child_of(tree.root, 1)).unwrap();
            assert!(!child.shared);
            assert_eq!(child.stats.len, 2);

            tree.begin(Spec::halving(4)).unwrap();
            run(&mut tree, 1, &mut Uniform);
            let open = last != Step::Illegal;
            assert_eq!(tree.outcome().played_action(), Some(u8::from(open)));
            let reason = if open && stop {
                StopReason::Decided
            } else {
                StopReason::Budget
            };
            assert_eq!(tree.outcome().stop_reason(), Some(reason));
        }
    }
}

#[test]
fn a_node_limit_can_cut_a_packet_before_its_terminal_leader() {
    for stop in [false, true] {
        let mut tree = Search::new(
            Fork::Limited,
            Config {
                node_limit: Some(4),
                limit_new_terminals: true,
                ..config(stop)
            },
        );
        tree.begin(Spec::halving(6)).unwrap();
        // The first packet opens both children. In the next packet
        // edge 0 uses the last slot and then hits the cap on its second
        // reply. Neither of the visits assigned to edge 1 can run.
        run(&mut tree, 4, &mut Uniform);
        assert_eq!(tree.root_new, [2, 1]);
        assert_eq!(tree.outcome().played_action(), Some(0));
        assert_eq!(tree.outcome().stop_reason(), Some(StopReason::NodeLimit));
    }
}
