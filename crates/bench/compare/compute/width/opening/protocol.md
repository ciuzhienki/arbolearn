# Can the First Halving Round Skip Value Completion?

## Question

When a new root has no evidence on any of the least visited candidates, all of them share one missing value. With the standardized transform, their order depends only on the initial scores and the deterministic edge tie rule. Can the engine avoid repeating a full value calculation at each serial visit? The [patch](candidate.patch) must preserve the allocation, the reply order, and the recommendation. It must avoid new settings and allocations.

Compare the same production Rust library with and without the patch. Build both with Rust 1.101.0 and optimization level three. Use separate crate metadata and two identical instantiations of the same [driver](tree.rs) in one native binary. Use one pinned logical CPU. Record toolchain and CPU information, setup time, and build time separately. A comparison of the reference function with itself checks timing noise and order effects. It cannot exclude a change in code layout between libraries.

## Frozen Inputs

The [source list](inputs.sha256) names the production inputs. The [probe](probe.rs) defines the mixer, action weights, order, and 14 cases numbered from zero. Play a fresh alternating tree with a fixed fanout of three below the root and deterministic, cheap synthetic leaf scores. This isolates routing and construction. It models neither an expensive neural evaluation nor a game distribution. Use every case. Root budgets extend from 8 to 128, with 4 to 256 legal actions. Include uniform tied priors without noise, a mask, retained visits, the Gumbel transform and larger packets. Use the default halving cap, tracking and standardized transform unless a case explicitly changes the setting.

Before any timings, compare complete runs on 512 roots per case, with one cancellation on each pass for seeds divisible by three. Compare placements, request counts, state keys, depth and width, recommendations, node count, per-action visits, priors, values, and improved probabilities including floating-point bits. Also compare the action checksums for every timing block. Stop on any discrepancy.

Use disjoint integer ranges before applying the mixer. For each command supply the starting index, number of independent starts per case and block, and number of blocks.

```sh
probe audit 10000 512 1
probe sham 1000000 256 24
probe clock 2000000 512 24
```

## Decision

In each block permute cases and use a seeded choice of ABBA or BAAB for each case, after eight warmup calls per implementation. Use the sum of the two timed windows per implementation. Include search construction through action extraction and release of the tree. Compute the log ratio of revised to reference duration. Each block contributes the unweighted mean over the five default single-visit cases 1 to 5, representing roots with 16 and 64 actions at small budgets.

Report the median across 24 blocks, the central order statistic interval from ranks 7 through 18, and the exact one-sided sign test against a 3% saving. Count ties against the proposed change. Under independent blocks and a continuous distribution the interval covers the median with probability at least 95%. On a shared virtual machine the independence assumption is approximate. The paired timings describe that host. Include all blocks, both orderings, and every individual case. Flag a comparator with an absolute median displacement above 2% in the aggregate sham run as inconclusive.

Only pursue a production change if the audit matches, the primary median saves at least 3%, the one-sided sign test gives p below 0.05, the sham check holds, and no case has a median slowdown above 3%. Per-case estimates act as engineering vetoes, with no separate improvement claims. Require another architecture and end-to-end evidence before changing the core. Otherwise end this optimization and retain the measurements. Compilation, audit and diagnostic time count as research work. No training or task selection occurs here.
