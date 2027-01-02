# What Does a Particle Represent in Tree Search?

In Monte Carlo tree search (MCTS), ask what a draw represents, which distribution it came from, and which quantity the planner estimates. A particle can represent a hidden state, one candidate action, or an entire simulated future. The same normalization formula can serve all three purposes.

## Three Uses of PMCTS

| Name in the Source | What the Search Does |
|---|---|
| [Particle Monte Carlo Tree Search](https://arxiv.org/pdf/2605.08982v4#page=5), Oren et al. | Draw paths independently from one snapshot of a search tree. Combine their returns in a batch. |
| [Parallel Monte Carlo Tree Search](https://arxiv.org/pdf/2102.03518#page=14), Ma et al., Figure 4 | Solve trajectory optimization problems for different lane changes in parallel. A lock protects selection and backup on the shared tree. |
| [Parameter Monte Carlo Tree Search](https://openreview.net/pdf?id=iv6Sw43IMl#page=1), chip placement submission | Search over network parameters to transfer a placement model between chip designs. |

Below, **PMCTS** means the first algorithm in [version 4 of the paper](https://arxiv.org/abs/2605.08982v4). The [authors' software archive](https://doi.org/10.4121/d19d81d6-ce24-4c3d-b4d2-606d0c635e4d.v1) lists an embargo until January 1, 2028. The description follows the paper.

## A Batch of Paths Through One Tree

Freeze the tree for one iteration. At each history let `p` be the search policy. [Equation 2](https://arxiv.org/pdf/2605.08982v4#page=3) gives one choice, `p(a) ∝ prior(a) exp(β Q(a))`. A path ends at a terminal state or the first frontier action. After the frontier, a leaf estimate stands for following the prior policy.

Why might this help? With finite actions and a fixed positive prior, differentiating the expected tree score under `p` with respect to `β` gives the variance of `Q` under `p`. Starting from `β = 0` and increasing it can only raise or preserve that expectation. [This guarantee concerns the tree scores](https://arxiv.org/pdf/2605.08982v4#page=20). A model that ranks two actions backwards can put ever more weight on the worse action.

**Simple PMCTS** draws independent paths from `p`. Each visited node receives the mean of the returns from that node and counts the paths that visited it. **Weighted PMCTS** uses a proposal `q`, for instance `q(a) ∝ p(a)^(1/η)` with `η > 1` to spread the draws. Follow [equations 7 through 10](https://arxiv.org/pdf/2605.08982v4#page=5) in order.

1. Multiply the ratios `p(a | h) / q(a | h)` along each path, using the history `h` at each decision. The proposal must cover the target support.
2. For retrospective weighting, replace **only the last expanded action's** numerator with its probability after expansion. Leave paths ending at an existing terminal unchanged. [Equation 28](https://arxiv.org/pdf/2605.08982v4#page=20) gives each path its original target probability times this final correction factor, then normalizes across paths. Applying the updated policy at every decision can give a different distribution.
3. Combine identical paths with identical deterministic evaluations by adding their weights. At each visited node normalize the weights of the paths through it to obtain `uᵢ`. Back up `sum(uᵢ Gᵢ)`, where `Gᵢ` is the return from that node.
4. Give that batch mass `1 / sum(uᵢ²)` in the running mean. This effective sample size (ESS) estimates precision. Merging duplicates preserves the weighted mean exactly. A batch of two identical paths has ESS one after merging. Two different paths reaching a [shared graph node](../model.md#nodes-as-classes-of-histories) can have different rewards or histories.

## Which Claims Hold?

[Theorems 4 and 5](https://arxiv.org/pdf/2605.08982v4#page=21) concern a **new batch**. Fix a finite tree and both policies, with finite actions, bounded rewards, exact deterministic dynamics, and positive target probabilities on searched actions. Draw whole paths independently and expand every sampled frontier action. Given the frontier, leaf estimates must be independent across draws, unbiased for the prior's value, and have finite second moments. One exact deterministic value can serve identical requests.

- **Exact.** At an existing node of positive reach, conditional on `n > 0` visits, the simple batch mean is unbiased and its variance is the single-return variance divided by `n`. With one particle, the same stochastic selection law, and a positive final weight, both variants give the same update as one ordinary search trajectory under that law.
- **Asymptotic.** As batch size grows, the normalized estimate before retrospective weighting converges almost surely to the search policy's value. After correction the error relative to the batch-dependent path target tends to zero almost surely. A biased leaf model can still give the wrong action.
- **Empirical.** The [temperature comparison in Figure 3](https://arxiv.org/pdf/2605.08982v4#page=9) favored 1.5 on 9 × 9 Go with 128 iterations. In a new domain, measure decisions, distinct evaluations, and elapsed time separately.

**Counterexample.** Let `p = (0.9, 0.1)`, `q = (0.5, 0.5)`, and returns be `(1, 0)`. The target mean is 0.9. With one draw the normalized weight is always one, so the expected estimate is 0.5. The unnormalized root estimate `(p/q) G` has expectation 0.9.

**Path filtering** changes the question again. Retaining only paths that pass a fixed test of positive probability estimates a conditional mean when the surviving weights are correct. Dropping every zero return above gives a mean of one whenever any path survives. That filter conceals the target's 10% failure probability. Keep the discarded probability mass when estimating risk.

## Other Uses of Sampling

**Candidate actions.** In [Sampled MuZero, Section 5.1](https://proceedings.mlr.press/v139/hubert21a/hubert21a.pdf#page=5), draw actions independently with replacement from `q`. For a desired prior `p`, each slot gets relative weight `p(a)/q(a)`. In a discrete menu, summing over repeated slots gives action mass proportional to `count(a) p(a)/q(a)`. For the same draws with positive total weight this exactly matches the one-step path masses before retrospective correction. Here it sets the **prior before search**. Visits supply the policy target. The paper's comparison to improvement over all actions is approximate.

When `p = q`, slots have equal weight. See [LightZero's uniform scoring branch](https://github.com/opendilab/LightZero/blob/main/lzero/mcts/ctree/ctree_sampled_muzero/lib/cnode.cpp#L941-L979). In Arbolearn, [fixed menus](../../../src/rl/planning/proposals/_fixed.rs) take `log_weight = log p − log q`. [Progressive widening](../continuous.md#separate-drawing-visiting-and-teaching) changes which slots exist as visits arrive.

**Beliefs.** In a partially observable Markov decision process (POMDP), a belief is a distribution over hidden states given the action and observation history. [Partially observable Monte Carlo planning (POMCP), Section 3.2](https://papers.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf#page=4) keeps simulated successors whose observation matches the real one. Exact matching needs positive probability. For continuous observations, [POMCP with observation widening (POMCPOW), Algorithm 2](https://cdn.aaai.org/ojs/13882/13882-40-17400-1-2-20201228.pdf#page=3) weights successors by the observation likelihood at a history. See [the Julia implementation](https://github.com/JuliaPOMDP/POMCPOW.jl/blob/master/src/beliefs.jl#L27-L31). Arbolearn's [sampled worlds](../sampled.md#what-a-game-supplies) rely on the caller to draw worlds given the observer's information.

**Resample trajectories.** A sequential Monte Carlo (SMC) planner can [draw ancestors before extending paths](https://arxiv.org/pdf/2504.06048#page=3). Under [the unbiased sampling condition in equation 3](https://arxiv.org/pdf/cs/0507025#page=2), a prefix of normalized mass `u` has expected offspring count `N u` among `N` offspring. With independent draws it still disappears with probability `(1 − u)^N`. [Twice sequential search](twice-search.md) tracks these descendants. PMCTS uses sequential importance weights and leaves this extra sampling step to future work.

**Parallel execution.** [Leaf, root, and tree parallelism](https://dke.maastrichtuniversity.nl/m.winands/documents/multithreadedMCTS2.pdf#page=4) describe where workers share search state. Arbolearn's [packets](../allocation.md#packet-semantics) freeze values while pending visits affect later routes. This dependence matters when applying the independent-draw results above.
