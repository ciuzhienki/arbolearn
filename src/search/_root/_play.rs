//! Choosing a root move from the completed visits, including during a search.

use super::{Halving, Ranking};
use crate::game::Utility;
use crate::search::_bounds::Pruning;
use crate::search::_route::{Completed, Scope};
use crate::search::{Environment, LowerBound, RootPolicy, Search};
use std::cmp::Reverse;

impl<G: Environment> Search<G> {
    /// Only completed visits count. The first support edge has the largest prior and wins ties.
    pub(in crate::search) fn played_edge(&self) -> Option<u32> {
        if self.is_chance(self.root) {
            return None;
        }
        let len = self.store.node(self.root)?.len;
        // A visit lead cannot rescue a refuted move even if two or more alternatives are still open when the budget expires.
        let mut pruning = Pruning::default();
        if self.store.distinct_bounds() {
            self.prune_into(self.root, true, &mut pruning);
            if pruning.settled {
                return Some(pruning.keeper);
            }
        }
        let allowed = |e| !self.excluded(e) && pruning.pruned.binary_search(&e).is_err();
        let support = (0..len).filter(|&e| allowed(e));
        let mut probe = support.clone();
        let first = probe.next()?;
        if probe.next().is_none() {
            return Some(first);
        }
        if let RootPolicy::Halving { candidates } = self.spec.root
            && let Some(h) = &self.halving
        {
            // An explicitly empty shortlist has no schedule to extend.
            if candidates == 0 {
                return Some(first);
            }
            if let Some(edge) = self.played_halving(h, len, &pruning.pruned) {
                return Some(edge);
            }
        }
        // An exhausted shortlist can leave only moves found by the interior rule. Compare those moves by their own decision rule.
        let chosen = if self.config.interior.uses_index() {
            // Touched edges can be in any order. Use the edge index to break ties by prior.
            let stats = &self.store.stats;
            self.store
                .touched(self.root)
                .filter_map(|i| {
                    let edge = *stats.edge.get(i)?;
                    let visits = *stats.visits.get(i)?;
                    (visits > 0 && allowed(edge)).then_some((visits, Reverse(edge)))
                })
                .max()
                .map(|(most, Reverse(leader))| {
                    self.config
                        .lower_bound
                        .and_then(|rule| self.best_lower_bound(support, rule, most, leader))
                        .unwrap_or(leader)
                })
        } else {
            let policy = self.improved_root();
            support
                .filter(|&e| {
                    // An exact action counts as visited, even after statistics were reset.
                    self.store.stat(self.root, e).is_some_and(|i| {
                        self.store.stats.visits.get(i).is_some_and(|&n| n > 0)
                            || self
                                .store
                                .edge_proof(i, self.child_of(self.root, e))
                                .is_some()
                    })
                })
                .fold(None, |best: Option<(u32, f64)>, e| {
                    let p = policy.get(e as usize).copied().unwrap_or(0.0);
                    match best {
                        Some((_, bp)) if bp >= p => best,
                        _ => Some((e, p)),
                    }
                })
                .map(|(e, _)| e)
        };
        chosen.or(Some(first))
    }

    /// Compare original candidates, including those eliminated in earlier phases. Any completed new visit beats all untouched candidates.
    fn played_halving(&self, h: &Halving, len: u32, pruned: &[u32]) -> Option<u32> {
        let candidate = |e| {
            h.candidate.get(e as usize).copied().unwrap_or(false)
                && pruned.binary_search(&e).is_err()
        };
        let count = |edge: u32| {
            let placed = self.root_new.get(edge as usize).copied().unwrap_or(0);
            placed.saturating_sub(u64::from(self.placed_in_flight(edge)))
        };
        let compare = |scale, a: &(u64, f64, u32), b: &(u64, f64, u32)| {
            a.0.cmp(&b.0).then_with(|| {
                Ranking::new(self.config.transform, scale).compare(&h.base, (a.2, a.1), (b.2, b.1))
            })
        };
        if !self.store.bounded() {
            if self.store.completed_below(self.root) == 0 {
                // Every move has the same completed value, even with unequal numbers of pending visits.
                return (0..len)
                    .filter(|&e| candidate(e))
                    .map(|e| (0, 0., e))
                    .max_by(|a, b| compare(0., a, b))
                    .map(|(_, _, edge)| edge);
            }
            if let Some((scale, q)) = self.halving_values(Scope::Readout, 0) {
                let slots = self.store.touched(self.root);
                let stats = &self.store.stats;
                // A fresh completed visit beats every untouched candidate.
                let leader = slots
                    .filter_map(|i| {
                        let edge = *stats.edge.get(i)?;
                        if !candidate(edge) {
                            return None;
                        }
                        let completed = count(edge);
                        if completed == 0 {
                            return None;
                        }
                        Some((completed, q(i)?, edge))
                    })
                    .max_by(|a, b| compare(scale, a, b));
                if let Some((_, _, edge)) = leader {
                    return Some(edge);
                }
            }
        }

        // The support can include estimates inherited from a previous move, exact values, and missing candidates that need the mixture.
        let mut completed = Completed::default();
        self.completed_into(self.root, len, Scope::Readout, &[], &mut completed);
        let compare = |a: &(u64, f64, u32), b: &(u64, f64, u32)| compare(completed.scale, a, b);
        let best = completed
            .touched
            .iter()
            .filter_map(|t| {
                let edge = u32::try_from(t.edge).ok()?;
                if !candidate(edge) {
                    return None;
                }
                Some((count(edge), t.q, edge))
            })
            .max_by(compare);
        if let Some((visits, _, edge)) = best
            && visits > 0
        {
            return Some(edge);
        }
        // A zero budget or a first batch still in flight leaves every candidate tied on visits.
        (0..len)
            .filter(|&e| candidate(e) && self.store.stat(self.root, e).is_none())
            .map(|e| (0, completed.q_unvisited, e))
            .chain(best)
            .max_by(compare)
            .map(|(_, _, e)| e)
    }

    /// The support edge with the best lower confidence bound for the player to move among those with at least `rule.share` of the `most` completed visits of the leader and a standard error, ties to the lower edge (`docs/open-questions.md`, lower confidence bound for the played action).
    fn best_lower_bound(
        &self,
        support: impl Iterator<Item = u32>,
        rule: LowerBound,
        most: u64,
        leader: u32,
    ) -> Option<u32> {
        let mover = self.store.node(self.root)?.player;
        let bound = |e: u32| {
            let i = self.store.stat(self.root, e)?;
            let visits = self.store.stats.visits.get(i).copied()?;
            if rule.below_share(visits, most) {
                return None;
            }
            let error = self.root_edge_spread(i, mover)?.error?;
            // Match the action value exposed to callers. A proof can narrow this edge after its last sample, without changing the raw mean.
            let child = *self.store.stats.child.get(i)?;
            let raw = self.store.stats.q.get(i)?.of(mover);
            let value = self
                .store
                .edge_interval(i, child, mover)
                .map_or(raw, |(lo, hi)| raw.clamp(lo, hi));
            // A variance can overflow. A zero penalty ignores it.
            let score = if rule.level == 0. {
                value
            } else {
                value - rule.level * error
            };
            (!score.is_nan()).then_some(score)
        };
        // The visit leader keeps its place if it lacks a comparable error estimate. Equal scores follow prior order.
        let mut best = (leader, bound(leader)?);
        for edge in support {
            if edge != leader
                && let Some(score) = bound(edge)
                && (score > best.1 || (score == best.1 && edge < best.0))
            {
                best = (edge, score);
            }
        }
        Some(best.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::_testing::othello::Othello;
    use crate::_testing::{Hashed, Uniform, legal};
    use crate::driver::Evaluator;
    use crate::search::*;

    /// Scan the full table in prior order, including edges that never received a statistics slot.
    fn compare_with_full_scores(search: &Search<Othello>) {
        let Some(halving) = &search.halving else {
            return;
        };
        let mut best = None;
        for (e, score) in search.root_scores().into_iter().enumerate() {
            if !halving.candidate[e] {
                continue;
            }
            let pending = search
                .paths
                .iter()
                .filter(|path| {
                    path.request.is_some() && path.steps.first() == Some(&(search.root, e as u32))
                })
                .count() as u64;
            assert_eq!(u64::from(search.placed_in_flight(e as u32)), pending);
            let rank = (search.root_new[e] - pending, score);
            if best.is_none_or(|(current, _)| rank > current) {
                best = Some((rank, e as u32));
            }
        }
        let first = (0..halving.candidate.len() as u32).find(|&e| !search.excluded(e));
        assert_eq!(search.played_edge(), best.map(|(_, e)| e).or(first));
    }

    fn compare_reports(evaluator: &mut impl Evaluator<Othello>) {
        let mut position = Othello::new();
        for action in [19, 18, 17] {
            position.play(action);
        }
        let excluded = legal(&position)[0];
        for noise in [Noise::Zero, Noise::Drawn] {
            for transform in [Transform::Standardized, Transform::Gumbel] {
                let mut search = Search::new(
                    position,
                    Config {
                        transform,
                        ..Config::default()
                    },
                );
                for (budget, candidates, statistics) in [
                    (0, 16, Statistics::Reset),
                    (64, 3, Statistics::Reset),
                    (0, 2, Statistics::Keep),
                    (45, 16, Statistics::Keep),
                    (17, 1, Statistics::Reset),
                    (8, 0, Statistics::Keep),
                ] {
                    search
                        .begin(Spec {
                            root: RootPolicy::Halving { candidates },
                            statistics,
                            noise,
                            exclude: if statistics == Statistics::Keep {
                                vec![excluded]
                            } else {
                                vec![]
                            },
                            ..Spec::halving(budget)
                        })
                        .unwrap();
                    while search.outcome().stop_reason().is_none() {
                        let mut requests = Vec::new();
                        let report = search.step(5, &mut requests);
                        compare_with_full_scores(&search);
                        assert!(
                            !requests.is_empty()
                                || report.placed > 0
                                || matches!(report.status, Status::Finished(_))
                        );
                        for request in requests.into_iter().rev() {
                            let mut out = Vec::new();
                            evaluator.evaluate(&[&request.state], &mut out);
                            search
                                .resolve(
                                    request.token,
                                    Evaluation {
                                        value: out[0].value,
                                        actions: &out[0].actions,
                                        priors: &out[0].priors,
                                    },
                                )
                                .unwrap();
                            compare_with_full_scores(&search);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn adding_a_common_payoff_does_not_erase_the_halving_draw() {
        #[derive(Clone)]
        struct Flat(f64, bool, u8);

        impl Game for Flat {
            type Action = u8;
            type Utility = crate::game::ZeroSum;
            fn to_move(&self) -> u8 {
                0
            }
            fn legal_actions(&self, out: &mut Vec<u8>) {
                if !self.1 {
                    out.extend(0..self.2);
                }
            }
            fn play(&mut self, _: u8) {
                self.1 = true;
            }
            fn outcome(&self) -> Option<Self::Utility> {
                self.1.then_some(crate::game::ZeroSum(self.0))
            }
        }

        for seed in 0..8 {
            for budget in [2, 3, 5, 6] {
                let play = |value| {
                    let mut search = Search::new(
                        Flat(value, false, 2),
                        Config {
                            seed,
                            ..Config::default()
                        },
                    );
                    search.begin(Spec::halving(budget)).unwrap();
                    crate::search::_tests::run(&mut search, 1, &mut Uniform);
                    for a in search.outcome().actions() {
                        assert_eq!(a.value, Some(crate::game::ZeroSum(value)));
                        assert_eq!(a.improved, 0.5);
                    }
                    (
                        search.outcome().played_action(),
                        search.outcome().action_visits(0),
                    )
                };
                assert_eq!(play(1e12 + 0.99), play(0.), "seed {seed}, budget {budget}");
                let shortlist = |value| {
                    let mut search = Search::new(
                        Flat(value, false, 3),
                        Config {
                            seed,
                            ..Config::default()
                        },
                    );
                    search
                        .begin(Spec {
                            root: RootPolicy::Halving { candidates: 2 },
                            ..Spec::halving(budget)
                        })
                        .unwrap();
                    crate::search::_tests::run(&mut search, 1, &mut Uniform);
                    search.outcome().played_action()
                };
                assert_eq!(
                    shortlist(-1e12),
                    shortlist(0.),
                    "seed {seed}, budget {budget}"
                );
            }
        }
    }

    #[test]
    fn live_halving_choices_match_full_scores_before_and_after_each_reply() {
        compare_reports(&mut Uniform);
        compare_reports(&mut Hashed);
    }
}
