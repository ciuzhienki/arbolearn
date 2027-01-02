# Constant Totals and Decision Proofs

Freeze this diagnostic before running the two builds. The two motivating counterexamples are known. Their variants measure reach and cost, with no random population, hypothesis test, or default search change.

## Source and Controls

Use the search feature alone at `ae478d1b42e2ecea6b7044007c7d101a1dc89b0c` and the local repair. Hash every compiled source including the Dots implementation. The revised digest list is `inputs.sha256`. Substituting the two entries from `before.sha256` gives the baseline list. SHA-256 of the sorted lists, with two spaces before each path and LF endings, is `99fc73ce8a94689e2f54005243c5347fdfb0a1441c85868bfa90d4be44bc9c96` for the baseline and `1b42888e29548f1db9246bee236ce133c798c22624be531268699ee22835e05d` for the repair.

Start a fresh default search with sequential halving, at most 16 candidates, zero noise, and either 32 or 128 visits. Resolve one request at a time with uniform priors. Cross a declared total versus no total with ordinary bounds versus `ENCLOSE_RETURNS`. No edge pays or discounts a reward. Each build runs the same 888 cases in all eight settings. Keep short searches that finish early. Record the stop reason, recommendation, visits, visited root actions, graph size, number of evaluator rows including the root, and the intersection of root bounds after every step and resolution. Each row costs one evaluator call. Count the logical work without making speed claims.

## Decision Chains

Use three, four, or five players. The first three decide in order. They choose between ending at the next listed payoff and continuing, with the last choosing between the last two payoffs. Use these exact coordinates.

```text
(1/2,     0,       1/2)
(5/8,     1/8+d/2, 1/4-d/2)
(3/8-d,   1/8+d,   1/2)
(3/8-d,   1/4+d,   3/8)
```

Use `d` in `{2^-54, 2^-52, 1/16}`. Backward induction selects the third, third, and first payoffs, respectively, moving from the last decision back to the root. The smallest gap at the middle decision can reverse the root choice even though its cost is at least 1/8 before scaling.

## Lotteries

Use two through five players. The first player chooses a sure `(r,1-r)` or passes to a forced reply by the second player leading to chance. Use `r` in `{1/16, 1/8, 3/16}` and `d` in `{-2^-54, 0, 2^-54, 1/64}`. The weights `(1/2,1/2-r-d,r+d)` in this order pay `(0,1)`, `(0,1)`, and `(1,0)`. The payoff of the chooser is exactly representable, while the other coordinate may round. Compare exact rational normalization for strict bounds with ordered binary64 multiply and add, reciprocal mass scaling, and clipping to the utility range for ordinary bounds. Confirm that both oracles rank the root actions identically. Count exact rational misses by ordinary bounds separately.

For both synthetic families, append a constant 1/16 for each additional player, multiply every payoff by 1 or 1/2, rotate player labels through all positions, and run both legal decision orders. Preserve action labels and chance order. Use the first payoff for every leaf estimate and terminal extrema for each player for the range. Require exact binary64 inputs and exact terminal totals. The chains contribute 144 cases and the lotteries contribute 672.

## Integer Game

Use the library's 2 by 2 Dots and Boxes transitions with two, three, or four players, their original transposition keys, and zero estimates. For four or six remaining edges, take the first 12 distinct positions per setting. Starting with index zero, sort edges 0 through 11 by SHA-256 of ASCII `sums-v1/{players}/{remaining}/{index}/{edge}`, play the prefix, and advance the index on every attempt. Rebuild edges, scores, turns, and keys independently. The 72 positions measure the cost of giving up an unsafe inference even on integer scores.

Enumerate all continuations by backward induction. A child vector survives when its mover coordinate meets or exceeds every rival child's minimum. A guaranteed action has a minimum at least as high as every rival maximum. Independent tie choices per occurrence give an outer set of possible values and actions if shared states require one consistent policy. Absence proves error, membership alone does not prove optimality. The guarantee is sufficient under either convention. Keep ambiguous decisions apart from both. Test interval coverage against the entire outer set and distinguish a partial miss from excluding every vector.

## Decision

Reject a repair that certifies any unsupported action or excludes an oracle value under its specified arithmetic. Investigate any partial miss on a shared graph before drawing conclusions about a single consistent policy. Compare recommendations at the budget cap separately from proofs. Break out the number solved, guarantee coverage, visited actions, visits, evaluator calls, and graph size by task, budget, arithmetic, and declaration, with player counts for integer games. Use the no-total pair to detect unrelated changes. Keep every failure and stop this comparison after the fixed panel. The work counts cannot price directed rounding or scans over coordinates.
