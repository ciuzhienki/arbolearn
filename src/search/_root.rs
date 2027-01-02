//! The root: sequential halving over Gumbel-sampled candidates, the root support, and the played action.

#[cfg(test)]
mod _action_tests;
mod _actions;
pub(super) use _actions::ActionOrder;
mod _play;
mod _quota;
mod _ranking;
mod _stop;
mod _view;
use _ranking::Ranking;
pub use _view::HalvingView;

use super::_route::{Completed, Scope};
use super::_store::Kind;
use super::{Noise, RootPolicy, Search};
use crate::alloc::phases;
use crate::game::{Step, Utility};
use crate::search::Environment;

/// The state of sequential halving for one search.
///
/// A phase records the number of survivors and the cumulative number of new visits per survivor. The widths and quotas follow `mctx`. By default the search fixes the shortlist at the start of a phase. With `Config::reconsider` it uses the first round of the new phase to pick survivors.
#[derive(Clone, Debug)]
pub(super) struct Halving {
    /// `g + log prior` of every root edge, negative infinity for a zero prior.
    base: Vec<f64>,
    /// Whether each root edge is a candidate.
    candidate: Vec<bool>,
    /// `(survivors, quota)` for each phase.
    phases: Vec<(usize, u32)>,
    /// The current phase.
    phase: usize,
    /// During a delayed cut, the new width and the visit count before the first round.
    admission: Option<(usize, u32)>,
    /// The root edges that survive into the current phase.
    survivors: Vec<u32>,
    /// Scratch space: the completed values of the root.
    completed: Completed,
    /// Completed Q before adding the draw. Only survivors need current entries.
    values: Vec<f64>,
    /// Scratch space for edges tied at the last affordable visit count.
    tied: Vec<u32>,
    /// Whether each root edge can take no more visits in this search.
    saturated: Vec<bool>,
}

impl<G: Environment> Search<G> {
    /// Bounds can refute an action before its quota is full. Preserve the original draws and quotas for the remaining candidates. If they all have proofs, spend the next packet on open alternatives instead.
    pub(super) fn halving_open(&mut self, pruning: &mut super::Pruning) -> bool {
        if matches!(self.spec.root, RootPolicy::Halving { candidates: 0 }) {
            return true;
        }
        let Some(h) = &mut self.halving else {
            return false;
        };
        if !pruning.pruned.is_empty() {
            h.survivors
                .retain(|e| pruning.pruned.binary_search(e).is_err());
        }
        if h.survivors.len() > pruning.frozen.len() {
            return true;
        }
        pruning.frozen.sort_unstable();
        h.survivors
            .iter()
            .any(|e| pruning.frozen.binary_search(e).is_err())
    }

    /// The stored index before any root exclusions. Advancing can also select an excluded move.
    pub(super) fn root_edge(&self, action: G::Action) -> Option<u32> {
        self.store.find_edge(self.root, action)
    }

    /// Whether a root edge is excluded, by the inputs of the search or as illegal on the history of the root.
    pub(super) fn excluded(&self, edge: u32) -> bool {
        self.root_mask.get(edge as usize).copied().unwrap_or(false)
    }

    /// Combines exclusions and actions illegal on the root history. Sequential halving needs the mask before drawing candidates. Recompute it after a move, a change of exclusions, or a reordering of restricted actions.
    pub(super) fn mark_root(&mut self) {
        self.root_mask.clear();
        self.root_support = 0;
        self.root_uniform = false;
        let Some(node) = self
            .store
            .node(self.root)
            .filter(|n| n.kind != Kind::Terminal)
        else {
            return;
        };
        let len = node.len;
        self.root_uniform = node.kind == Kind::Decision;
        for e in 0..len {
            let Some(a) = self.store.action(self.root, e) else {
                self.root_mask.push(true);
                continue;
            };
            let answer = self.root_state.check_path(a);
            if answer != Step::Legal {
                self.path_answer();
            }
            let excluded = self.forbidden(a) || answer == Step::Illegal;
            if !excluded {
                self.root_support += 1;
                self.root_uniform &= self.store.prior(self.root, e) <= 0.0;
            }
            self.root_mask.push(excluded);
        }
    }

    /// The number of root edges that the search may consider.
    pub(super) fn root_support_len(&self) -> usize {
        self.root_support
    }

    /// The prior used for allocation on this path. Masking the root cannot change a later visit to that node through a cycle.
    pub(super) fn search_prior(&self, node: u32, edge: u32, at_root: bool) -> f64 {
        if at_root && self.root_uniform && self.root_support > 0 {
            1.0 / self.root_support as f64
        } else {
            self.store.prior(node, edge)
        }
    }

    /// Draws the Gumbel variables and the candidates of sequential halving, once the root is evaluated.
    pub(super) fn prepare_root(&mut self) {
        let RootPolicy::Halving { candidates } = self.spec.root else {
            return;
        };
        // Outcomes are not candidates: a chance root allocates by their probabilities.
        if self.halving.is_some() || self.is_chance(self.root) {
            return;
        }
        let len = self.store.node(self.root).map_or(0, |n| n.len);
        // Draw once per edge, including excluded ones, so a mask never shifts the random stream.
        let mut base = vec![0.; len as usize];
        if self.spec.noise == Noise::Drawn {
            self.rng.fill_gumbel(&mut base);
        }
        let mut survivors = Vec::with_capacity(self.root_support_len());
        for (e, score) in (0..len).zip(&mut base) {
            let prior = self.search_prior(self.root, e, true);
            if prior > 0.0 && !self.excluded(e) {
                *score += prior.ln();
                survivors.push(e);
            } else {
                *score = f64::NEG_INFINITY;
            }
        }
        let m = candidates.min(u32::try_from(survivors.len()).unwrap_or(u32::MAX));
        // Only the first m participate. All later comparisons break ties by edge, independently of partition order.
        if (m as usize) < survivors.len() {
            let score = |e: u32| base.get(e as usize).copied().unwrap_or(f64::NEG_INFINITY);
            survivors.select_nth_unstable_by(m as usize, |&a, &b| {
                score(b).total_cmp(&score(a)).then(a.cmp(&b))
            });
            survivors.truncate(m as usize);
        }
        let mut candidate = vec![false; len as usize];
        for &e in &survivors {
            if let Some(c) = candidate.get_mut(e as usize) {
                *c = true;
            }
        }
        // Scoring temporarily borrows the schedule separately from the graph. Move one pointer per packet.
        self.halving = Some(Box::new(Halving {
            base,
            candidate,
            phases: phases(m, self.spec.budget.unwrap_or(0)),
            phase: 0,
            admission: None,
            survivors,
            completed: Completed::default(),
            values: vec![0.0; len as usize],
            tied: Vec::with_capacity(m as usize),
            saturated: vec![false; len as usize],
        }));
    }

    /// Dense scores for tests comparing the played action with the full candidate list.
    #[cfg(test)]
    pub(super) fn root_scores(&self) -> Vec<f64> {
        let Some(h) = &self.halving else {
            return Vec::new();
        };
        let len = self.store.node(self.root).map_or(0, |n| n.len);
        let mut scores = vec![0.0; len as usize];
        let order = self.write_root_values(0..len, &mut Completed::default(), &mut scores);
        order.display(&h.base, 0..len, &mut scores);
        scores
    }

    /// All support edges still contribute to completion and scaling. Only the survivors need scores for allocation, so a packet costs work proportional to touched edges plus survivors.
    fn write_root_values(
        &self,
        candidates: impl Iterator<Item = u32>,
        completed: &mut Completed,
        values: &mut [f64],
    ) -> Ranking {
        let len = self.store.node(self.root).map_or(0, |n| n.len);
        self.completed_into(self.root, len, Scope::Root, &[], completed);
        for e in candidates {
            if let Some(q) = values.get_mut(e as usize) {
                *q = completed.q_unvisited;
            }
        }
        for t in &completed.touched {
            if let Some(q) = values.get_mut(t.edge) {
                *q = t.q;
            }
        }
        Ranking::new(self.config.transform, completed.scale)
    }

    // Includes masked edges. Use only without a mask or for an upper bound.
    #[inline]
    fn max_root_visits(&self) -> Option<u64> {
        let counts = self.store.stats.visits.get(self.store.touched(self.root))?;
        counts.iter().copied().max()
    }

    /// With the standardized transform, visited candidates only need their own values and the largest completed count over the support. Elimination can leave very few candidates at a wide root.
    fn score_visited(&self, h: &mut Halving) -> Option<Ranking> {
        let root = self.store.node(self.root)?;
        if self.config.transform != super::Transform::Standardized
            || self.root_support_len() != root.len as usize
            || h.survivors.len() > root.stats.len as usize
        {
            return None;
        }
        let s = &self.store.stats;
        let scale = self.noise.scale(self.max_root_visits()?);
        for &edge in &h.survivors {
            let i = self.store.stat(self.root, edge)?;
            if *s.visits.get(i)? == 0 {
                return None;
            }
            let mut q = s.q.get(i)?.of(root.player);
            if self.store.bounded()
                && let Some((lo, hi)) = self.store.edge_interval(i, *s.child.get(i)?, root.player)
            {
                q = q.clamp(lo, hi);
            }
            *h.values.get_mut(edge as usize)? = q;
        }
        Some(Ranking::new(self.config.transform, scale))
    }

    /// Marks a root edge as unable to take more visits in this search.
    pub(super) fn saturate(&mut self, edge: u32) {
        if let Some(flag) = self
            .halving
            .as_mut()
            .and_then(|h| h.saturated.get_mut(edge as usize))
        {
            *flag = true;
        }
    }

    /// Visits left to place, or the largest possible packet in an open-ended search.
    pub(super) fn remaining(&self) -> u32 {
        self.spec.budget.map_or(u32::MAX, |b| {
            b.saturating_sub(u32::try_from(self.total_new).unwrap_or(u32::MAX))
        })
    }

    /// Whether the budget is spent: the visits placed below the root reached it.
    ///
    /// Visits that end at terminals or exact children cost no evaluation but count, because the schedule of sequential halving is a number of visits; counting evaluations instead played no better in the experiments of the fourth stage (`docs/open-questions.md`, budget spent on exact children).
    pub(super) fn spent(&self) -> bool {
        self.remaining() == 0
    }
}

#[cfg(test)]
mod tests {
    use crate::_testing::othello::Othello;
    use crate::game::{Game, ZeroSum};
    use crate::search::_throughput::Wide;
    use crate::search::{Config, Evaluation, Noise, RootPolicy, Search, Spec};

    fn evaluated<G: Game<Utility = ZeroSum>>(game: G, spec: Spec<G::Action>) -> Search<G> {
        let mut search = Search::new(
            game,
            Config {
                seed: 47,
                ..Config::default()
            },
        );
        search.begin(spec).unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        let root = requests.pop().unwrap();
        let mut actions = Vec::new();
        root.state.legal_actions(&mut actions);
        search
            .resolve(
                root.token,
                Evaluation {
                    actions: &actions,
                    priors: &vec![1.; actions.len()],
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
        search
    }

    #[test]
    fn residual_visits_compete_after_catch_up_and_stop_at_the_admission_limit() {
        let mut search = evaluated(
            Othello::new(),
            Spec {
                noise: Noise::Zero,
                ..Spec::halving(u32::MAX)
            },
        );
        let h = search.halving.as_mut().unwrap();
        h.survivors.reverse();
        h.phases.clear();
        let mut out = Vec::new();
        // A lower count wins over a better tie break. Once level,
        // the same edge can compete for another visit.
        search.root_new.copy_from_slice(&[5, 2, 1, 2]);
        search.allocate_halving(3, &mut out);
        assert_eq!(out, [(1, 1), (2, 2)]);
        search.root_new.fill(0);
        search.allocate_halving(u32::MAX, &mut out);
        let q = u32::MAX / 4;
        assert_eq!(out, [(0, q + 1), (1, q + 1), (2, q + 1), (3, q)]);

        // Even an out-of-budget counter cannot wrap the shortcut for
        // complete rounds into assigning visits to capped edges.
        search.root_new.fill(u64::MAX);
        search.allocate_halving(8, &mut out);
        assert!(out.is_empty());

        // One admission is taken. Catching up to the old quota
        // does not use the last one. A saturated edge cannot take it.
        search.halving.as_mut().unwrap().admission = Some((2, 4));
        search.root_new.copy_from_slice(&[5, 2, 4, 4]);
        search.allocate_halving(32, &mut out);
        assert_eq!(out, [(1, 3)]);
        search.saturate(1);
        search.allocate_halving(32, &mut out);
        assert_eq!(out, [(2, 1)]);
    }

    #[test]
    fn partial_packets_match_single_visits_with_frozen_scores() {
        for noise in [Noise::Zero, Noise::Drawn] {
            let mut search = evaluated(
                Wide(None),
                Spec {
                    noise,
                    root: RootPolicy::Halving { candidates: 257 },
                    ..Spec::halving(8192)
                },
            );
            assert_eq!(search.step(37, &mut Vec::new()).placed, 37);
            let mut serial = search.clone();
            let mut counts = vec![0_u32; search.root_new.len()];
            let mut packet = Vec::new();
            // The first 220 units cover the unvisited candidates. The
            // last 37 compete with candidates that returned a value.
            for k in 1..=257 {
                let e = serial.next_halving().unwrap() as usize;
                serial.root_new[e] += 1;
                counts[e] += 1;
                if matches!(k, 2 | 7 | 128 | 220 | 257) {
                    search.allocate_halving(k, &mut packet);
                    let expected = counts
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &n)| (n > 0).then_some((i as u32, n)))
                        .collect::<Vec<_>>();
                    assert_eq!(packet, expected);
                    assert_eq!(
                        search.halving.as_ref().unwrap().survivors,
                        serial.halving.as_ref().unwrap().survivors
                    );
                }
            }
        }
    }

    #[test]
    fn whole_rounds_agree_with_scoring_including_at_barriers() {
        let mut search = evaluated(Othello::new(), Spec::halving(128));
        let mut initial = search.halving.take().unwrap();
        assert_eq!(initial.survivors.len(), 4);
        initial.survivors = vec![3, 1, 0, 2];
        let quota = initial.phases[0].1;
        for n in [0, quota - 1, quota] {
            for uneven in [false, true] {
                search.root_new.fill(u64::from(n));
                search.root_new[2] += u64::from(uneven);
                for saturated in [false, true] {
                    initial.saturated[3] = saturated;
                    for k in [1, 3, 4, 8, 4 * quota, 4 * quota + 1] {
                        let mut reference = initial.clone();
                        let mut expected = Vec::new();
                        search.allocate_scored(&mut reference, k, &mut expected);
                        search.halving = Some(initial.clone());
                        let mut actual = Vec::new();
                        search.allocate_halving(k, &mut actual);
                        let h = search.halving.as_ref().unwrap();
                        assert_eq!(actual, expected);
                        assert_eq!(h.phase, reference.phase);
                        assert_eq!(h.survivors, reference.survivors);
                    }
                }
            }
        }
    }

    /// Repeatedly offer one packet without committing any visits.
    #[test]
    #[ignore = "run this timing probe in release mode"]
    fn throughput_of_partial_halving_packets() {
        use std::hint::black_box;
        use std::time::Instant;

        fn measure<G: Game>(search: &mut Search<G>, k: u32, calls: u32) {
            let width = search.halving.as_ref().unwrap().survivors.len();
            let mut packet = Vec::new();
            search.allocate_halving(k, &mut packet);
            assert_eq!(packet.iter().map(|&(_, n)| n).sum::<u32>(), k);
            let mut blocks = [0.; 31];
            for time in &mut blocks {
                let start = Instant::now();
                for _ in 0..calls {
                    search.allocate_halving(black_box(k), &mut packet);
                    black_box(&packet);
                }
                *time = start.elapsed().as_nanos() as f64 / f64::from(calls);
            }
            blocks.sort_unstable_by(f64::total_cmp);
            println!(
                "halving width={width} packet={k} noise={:?} calls={calls} median_ns={:.1} p95_ns={:.1}",
                search.spec.noise,
                blocks[blocks.len() / 2],
                blocks[(blocks.len() * 95).div_ceil(100) - 1]
            );
        }

        measure(&mut evaluated(Othello::new(), Spec::halving(256)), 2, 1024);
        for noise in [Noise::Drawn, Noise::Zero] {
            let mut search = evaluated(
                Wide(None),
                Spec {
                    noise,
                    root: RootPolicy::Halving { candidates: 4096 },
                    ..Spec::halving(8192)
                },
            );
            // In a complete tie even the last edge can displace a winner.
            search.halving.as_mut().unwrap().survivors.reverse();
            measure(&mut search, 2, 2);
            measure(&mut search, 256, 1);
        }
    }
}
