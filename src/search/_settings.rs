//! The settings of a search object and the inputs of one search.

use super::Error;
use crate::alloc::Sigma;

/// Settings that belong to a search object rather than to one call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Config {
    /// The prior strength of the improved policy. Under [`Transform::Gumbel`] its scale must stay finite over the full range of `u64` visit counts, including counts inherited from previous searches.
    pub sigma: Sigma,
    /// The seed of every random draw.
    pub seed: u64,
    /// Once per newly evaluated decision, permute actions with identical stored priors using a stream derived from [`Self::seed`] and node allocation. This includes the root, independently of [`Noise`]. Later ties and widening follow that fixed order. Existing nodes and chance outcomes retain their order. By default the evaluator determines the order within each group.
    pub shuffle_equal_priors: bool,
    /// Maximum stored nodes, including the root, terminals, chance nodes, and unevaluated nodes. Zero leaves room for the root. The default, `None`, has no configured limit.
    ///
    /// The first expansion that would exceed the limit stops routing. Existing requests can still resolve or be cancelled. Reusing an existing node needs no new slot. This bounds the node count only. Memory for actions, statistics, and evaluator state varies by game.
    pub node_limit: Option<u32>,
    /// Up to how many completed visits per incoming edge a shared child can supply without another descent. `None` counts the child's full lead (default). `Some(0)` always descends, while retaining the shared evaluator cache, bounds, and statistics. A positive cap counts visits already sent to the child, including kept ones. Lower caps can use more evaluations at the same visit budget.
    pub catch_up_limit: Option<u32>,
    /// How interior nodes allocate their visits.
    pub interior: Interior,
    /// At interior decisions, restrict each allocation to the first `max(k + f, 1 + floor(sqrt(n)))` available actions in prior order. Here `k` is the number of visits to allocate, `f` counts visits in flight and `n` counts completed visits on outgoing edges. Blocked actions leave room for later ones. The root, chance nodes and proof bounds retain their full support. Off by default.
    pub progressive_widening: bool,
    /// At each halving cut, let the previous survivors compete for the first round of the narrower phase. With one visit per packet and no pending work, this reconsiders the scores after each visit as in `mctx`. Larger packets share one set of scores. By default the full shortlist is chosen at the phase boundary. Interior roots ignore this setting.
    pub reconsider: bool,
    /// How completed values become the logits that the tracker and the root add to the priors.
    pub transform: Transform,
    /// Limit the visit factor of the final standardized root scores. With `Some(k)` the multiplier uses `sqrt(min(max_visits, k))`. Useful when replaying cached predictions inflates counts. This affects recommendations and improved targets, including ties between halving finalists. It leaves allocation, halving cuts, Q, residuals, index leaders, and Gumbel transforms unchanged. Early stopping may see a different winner. Default `None`.
    pub root_scale_limit: Option<std::num::NonZeroU32>,
    /// Stop with [`StopReason::Decided`](crate::search::StopReason::Decided) when the played action is fixed. Covers UCT and PUCT visit leaders, a sole halving candidate, worst-case Gumbel score separation and certified terminal finalists. Requires proof bounds off. With [`Config::lower_bound`], only index roots whose rivals cannot reach the minimum visit share qualify. Leave off for training or when all visits matter.
    pub stop_when_decided: bool,
    /// Spend a finite budget on value targets even when a decision root has one legal action, or bounds settle the move before its payoff is known. A proven return can still end the search early. By default a forced root returns [`StopReason::SingleAction`](crate::search::StopReason::SingleAction) and a proven move suffices for [`StopReason::Solved`](crate::search::StopReason::Solved). Leave [`Self::stop_when_decided`] off to keep evaluating the move.
    pub search_single_action: bool,
    /// Whether the evaluator scores chance nodes: their afterstate value blends into the expectation over outcomes with the weight of one visit, as in Stochastic MuZero. When it is off, the default, chance nodes need no evaluation, and evaluators never see them.
    pub afterstates: bool,
    /// Place only one visit when expansion first discovers a terminal node.
    /// By default the rules can absorb the entire allocation immediately.
    /// Use this for comparisons with recurrent search, where the first transition has to be evaluated before more visits can reach it.
    /// Surplus visits follow [`Self::spill`]. A cached terminal always absorbs all visits. Path-only terminal results do not create a new node.
    pub limit_new_terminals: bool,
    /// Whether nodes keep the variance of their values, split into noise and luck, which [`Outcome::spread`](crate::search::Outcome::spread) and [`ActionStats::spread`](crate::search::ActionStats::spread) report (`docs/design/estimation.md`, variance and uncertainty). It changes no allocation and no value. Off by default, since it costs two numbers per player and node and a pass over the children at each backup.
    pub variance: bool,
    /// For UCT or PUCT at the root, play the action with the best lower confidence bound, `value - level * error`, among actions with at least `share` of the leader's completed visits. A leader without an error estimate keeps its place. Enables [`Config::variance`]. On Othello endgames this improved play under PUCT with [`LowerBound::default`] (`docs/open-questions.md`, lower confidence bound for the played action). Off by default.
    pub lower_bound: Option<LowerBound>,
    /// Where visits go that a child returns because it awaits a requested evaluation, or that a fresh leaf returns beyond the one it takes.
    pub spill: Spill,
}

/// The rule of [`Config::lower_bound`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowerBound {
    /// How many standard errors the bound lies below the value.
    pub level: f64,
    /// The least share of the visits of the most visited action that an action needs for its bound to count.
    pub share: f64,
}

impl LowerBound {
    // Compare in the same units for both early stopping and the final readout.
    pub(super) fn below_share(self, visits: u64, most: u64) -> bool {
        (visits as f64) < self.share * most as f64
    }

    /// A penalty for a fixed visit budget without tuning the level or share.
    /// For `n = max(budget, 1)`, admit actions with at least `1 / sqrt(n)`
    /// of the leader's visits and subtract `sqrt(2 ln(n))` standard errors.
    /// This is a ranking heuristic for index roots. Correlated tree returns give no coverage guarantee. See the paired PUCT and UCT checks in
    /// `docs/design-evidence.md`.
    #[must_use]
    pub fn adaptive(budget: u32) -> Self {
        let n = f64::from(budget.max(1));
        Self {
            level: (2.0 * n.ln()).sqrt(),
            share: n.sqrt().recip(),
        }
    }
}

impl Default for LowerBound {
    /// The numbers of KataGo: five standard errors, among actions with at least 0.15 of the visits of the most visited.
    fn default() -> Self {
        Self {
            level: 5.0,
            share: 0.15,
        }
    }
}

/// Where the visits go that a child returns without placing them (`archives/research/proposal-stage-6.md`, design B).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Spill {
    /// To the other edges of the same node, with values frozen, until a round places nothing: the default until the sixth stage. It fills larger batches with large packets, from the siblings of leaves already requested, but with several batches in flight a later packet follows the line of the first, collides, and spills to siblings deep in that line (`archives/research/experiments-stage-6.md`).
    Lateral,
    /// Back to the driver, which routes them once more from the root: the default (`docs/design/allocation.md`, support and capacities). Visits that met a request in flight, and those a fresh leaf returned, stay counted in flight on the edges of their path until that request resolves, so that the next route from the root turns away from the line at the shallowest node whose siblings are close, as in the batches of Leela Chess Zero and of Cazenave. Illegal edges and the quotas of halving still spill at their node.
    #[default]
    Root,
}

/// How completed values become logits for the improved policy (`docs/design/estimation.md`, normalization).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Transform {
    /// The transform of Gumbel MuZero, `(c_visit + max N) * c_scale * q`, on values that each node rescales to the interval from 0 to 1, with the constants of [`Config::sigma`].
    Gumbel,
    /// `sqrt(max N) * q / s` on values that no node rescales, where `s` estimates the noise of one evaluation over the search from the differences between evaluated nodes and the nearest decision nodes above them. The default, because it beat [`Transform::Gumbel`] under random playouts and with a network in Go and matched it under a sharp evaluator, with no constant of its own (`docs/open-questions.md`, tracking under noisy values); it ignores [`Config::sigma`].
    #[default]
    Standardized,
}

/// The rule by which a node below the root, or the root under [`RootPolicy::Interior`], allocates a packet of visits.
///
/// Tracking is the default. With a network trained on the visits of PUCT, PUCT below a root of sequential halving beat tracking below it by 90 to 130 Elo in 9 by 9 Go, while on Othello with a static evaluator tracking was not weaker (`docs/open-questions.md`, default rule of interior nodes). UCT is a baseline for evaluators without useful priors.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Interior {
    /// Tracking of the improved policy of Gumbel MuZero, with no constant of its own.
    #[default]
    Tracking,
    /// Track the reverse-KL policy of Grill et al. on range-normalized completed values. Its weight is sqrt(N) / (N + width), where N is the completed node count. Also supplies the improved root target.
    /// Halving still uses the configured transform for ranking candidates.
    Regularized,
    /// UCT by water-filling. Every eligible edge gets a first visit, including edges with zero prior. Subsequent visits maximize `Q + c * sqrt(ln(parent) / n)` for the player to move. Counts include visits in flight and the parent also counts its evaluation. Equal scores favor the higher prior, then the earlier action. Under [`RootPolicy::Interior`] the most visited action wins by default. Its improved policy and missing values use a uniform reference over eligible actions.
    Uct {
        /// Finite, nonnegative exploration strength in the units of the game's returns.
        c: f64,
    },
    /// PUCT by water-filling, with the conventions of the `medit` engine: raw values for the player to move, an exploration factor `c * sqrt(1 + n)` over the visits of the node, in flight included, and unvisited edges valued at the value of the node less `fpu * sqrt(visited prior)`. The root under this rule plays the action with the most completed visits.
    Puct {
        /// The exploration constant; `medit` uses 1.25.
        c: f64,
        /// Finite reduction of the value of unvisited edges. `medit` uses 0.2.
        fpu: f64,
        /// The value for the player to move that a visit in flight counts as, a virtual loss, or `None` to leave values alone and count such visits in the exploration term only. `medit` counts them as losses, `Some(-1.0)` for values in `[-1, 1]`, which spreads the visits of a packet over more edges; it should be the worst value of the game.
        loss: Option<f64>,
    },
}

impl Interior {
    pub(super) fn uses_index(self) -> bool {
        matches!(self, Self::Puct { .. } | Self::Uct { .. })
    }
}

/// How the root spends its visits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootPolicy {
    /// Sequential halving over `candidates` actions sampled with Gumbel draws; needs a budget.
    Halving { candidates: u32 },
    /// The rule of interior nodes, [`Config::interior`], applied at the root as well; works without a budget.
    Interior,
}

impl RootPolicy {
    /// The fixed candidate cap used by [`Spec::halving`] and the device planner. For a cap derived from the budget use [`Self::adaptive`].
    pub const HALVING: Self = Self::Halving { candidates: 16 };

    /// Interpret an external candidate count as in the Python and JAX planners. Zero selects the interior rule. A positive count caps sequential halving. Constructing `Halving { candidates: 0 }` directly still requests an empty shortlist on the host.
    #[must_use]
    pub const fn from_candidates(candidates: u32) -> Self {
        match candidates {
            0 => Self::Interior,
            _ => Self::Halving { candidates },
        }
    }

    /// Resolve the halving width for one decision using its visit budget. In a batch, clip the row budget to the search limit first. [`crate::alloc::candidate_limit`] keeps at least one candidate, even when the budget is zero.
    #[must_use]
    pub fn adaptive(budget: u32) -> Self {
        Self::Halving {
            candidates: crate::alloc::candidate_limit(budget),
        }
    }
}

/// Whether the root draws Gumbel variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// Draw them from the seeded generator, as self-play does.
    Drawn,
    /// Set them to zero, for deterministic play.
    Zero,
}

/// Whether a search keeps the statistics of the graph it starts from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Statistics {
    /// Forget visits and values, keeping evaluations, proofs, and structure, as a fresh search with a cache of evaluations; for searches that produce training targets.
    #[default]
    Reset,
    /// Keep them, for play; the budget counts new visits.
    Keep,
    /// Keep them and count the visits below the root toward the budget, inherited ones included, as engines count visits for play: the search adds only the visits that reuse did not keep, so reuse saves evaluations.
    Extend,
}

/// The inputs of one search.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec<A> {
    /// The visits that this search adds below the root, or under [`Statistics::Extend`] the visits below the root in all, or `None` for no limit.
    pub budget: Option<u32>,
    pub root: RootPolicy,
    pub noise: Noise,
    /// Root actions that this search must not consider. At a chance root the policy and its value condition on the remaining outcomes. The stored proof and bounds still describe the full distribution.
    pub exclude: Vec<A>,
    pub statistics: Statistics,
}

impl<A> Spec<A> {
    /// Check the search parameters before allocating a tree or starting workers. [`Search::begin`](super::Search::begin) performs the same checks and also requires the search to have no requests in flight.
    ///
    /// # Errors
    ///
    /// Returns [`Error::HalvingWithoutBudget`] for unbounded halving and [`Error::InvalidExploration`] for a negative exploration strength or non-finite parameters of the active rule, bound, or value transform.
    pub fn validate(&self, config: &Config) -> Result<(), Error> {
        if matches!(self.root, RootPolicy::Halving { .. }) && self.budget.is_none() {
            return Err(Error::HalvingWithoutBudget);
        }
        // The affine factor is monotone across counts, even with rounding. Check both endpoints because a finite coefficient alone cannot prevent infinity times zero at the bottom of the normalized range.
        if config.transform == Transform::Gumbel
            && (!config.sigma.scale_wide(0).is_finite()
                || !config.sigma.scale_wide(u64::MAX).is_finite())
        {
            return Err(Error::InvalidExploration);
        }
        let interior = config.interior;
        if interior.uses_index()
            && let Some(rule) = config.lower_bound
            && (!rule.level.is_finite() || !rule.share.is_finite())
        {
            return Err(Error::InvalidExploration);
        }
        if let Interior::Puct { c, .. } | Interior::Uct { c } = interior
            && (!c.is_finite() || c < 0.0)
        {
            return Err(Error::InvalidExploration);
        }
        if let Interior::Puct { fpu, loss, .. } = interior
            && (!fpu.is_finite() || loss.is_some_and(|value| !value.is_finite()))
        {
            return Err(Error::InvalidExploration);
        }
        Ok(())
    }

    /// Budget-adaptive halving for wide roots. [`RootPolicy::adaptive`] fixes the candidate cap when constructing this specification.
    /// Use the largest width `m` for which `m * ceil(log2 m) <= budget`, with at least one candidate. The actual width also respects the legal support.
    /// With very small budgets this can discard good moves under a weak prior.
    #[must_use]
    pub fn adaptive(budget: u32) -> Self {
        Self {
            root: RootPolicy::adaptive(budget),
            ..Self::halving(budget)
        }
    }

    /// Sequential halving with `budget` visits and 16 candidates, Gumbel draws on: the self-play default of `mctx`.
    #[must_use]
    pub fn halving(budget: u32) -> Self {
        Self {
            budget: Some(budget),
            root: RootPolicy::HALVING,
            noise: Noise::Drawn,
            exclude: Vec::new(),
            statistics: Statistics::Reset,
        }
    }
}

#[test]
fn zero_candidates_and_zero_visits_have_different_root_policies() {
    assert_eq!(RootPolicy::from_candidates(0), RootPolicy::Interior);
    assert_eq!(RootPolicy::from_candidates(16), RootPolicy::HALVING);
    assert_eq!(
        RootPolicy::from_candidates(u32::MAX),
        RootPolicy::Halving {
            candidates: u32::MAX
        }
    );
    assert_eq!(
        Spec::<()>::adaptive(0).root,
        RootPolicy::Halving { candidates: 1 }
    );
    assert_eq!(Spec::<()>::adaptive(64), Spec::halving(64));
}
