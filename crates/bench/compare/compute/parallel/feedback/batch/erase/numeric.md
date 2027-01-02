# Arithmetic and cost of removing proposal history

## Precision before measurement

Build a Rust worker against the same temporary library as [Mean](../reproduce.md). Preserve its plan and answer order. The new operation must accept only paid (count,m,x) triples in that order, total, bounds and K. Support K from 2 to 8 for this study. Reject an impossible input, nonfinite intermediate or inadequate scratch explicitly. Return no implicit fallback to Mean. Compute probabilities in binary64 and score-product differences in integers. Distinguish accuracy checks from proofs of the exact real estimator.

1. Check the full [exact order grid](checks.md) against rational arithmetic. Use every distinct order including cases with the same scores, tied bounds and count or score products near the machine limit.
2. Add 128 distinct development examples and 320 verification examples. Cover widths 1, 2, 3, 5, 8, 12, 16 and 24, K=2,3,4,6,8, and uniform, skewed, nearly constant, low-floor and near-limit inputs. Orders may be deliberately rare. Also check widths through 512 by agreement between the CPUs, mass closure, sign reversal on exchanging roles and finite outputs. The exact development cases have a 25 CPU minute allowance. The verification reference has 90 CPU minutes. If needed use fewer of the widest exact cases in a predetermined cyclic order, keeping the full width on the two machine checks.
3. Require no entry error above 1e−10, ℓ₁ error at most 1e−9 on exact cases, no nonfinite results, all zero on proportional scores and agreement on both CPUs. Account for differences even within tolerance. Allow one corrective round after a numerical or implementation failure. Preserve old attempts. Stop timing on failure.

### Costs on actual positions

Use the seven [opened groups](../coupled/learn/games/panels.md) of 16 games, all three phases. Fit no weights. The student multiplier starts at 2²⁴ everywhere. β=1 and β=2 use the same targets as the [learner](../coupled/learn/games/learning.md). K=4. On each position take 128 independent planning seeds. Share the paid order. Compare Mean and the new Order on exact same paid queries. Use the dense target for reference. Include [Linear](../linear.md), the sampled complete Cross and its [role-averaged](../coupled/exchange.md) version as secondary controls. Count visited scores and compute the conditional cost of shared three-slot compression for each gradient. Require exact replay of generated job IDs, slots and counts.

The primary paired score is mean squared coordinate error against the dense gradient, first averaged within each position and then within a game. Measure the fraction remaining after Order, with and without three-slot compression. Also report aggregate ratios, worst increases and the fraction over 1.1. Treat all 112 games as reused data. Use median intervals with the 43rd and 70th order statistics per temperature and compression setting. A useful mechanism signal requires an upper endpoint below 0.98 at one setting. Include a diagnostic of compression bias from rounding and one-step model error separately. Formal tests of generalization would require new games or tasks.

Time the same methods on a distinct planning stream, 24 paired blocks on each CPU, on one thread. Use 12 block orders twice, forward then backward. Include planning, constructing a paid slice, gradient alone and the additional three-slot compression as separate costs. Use one measurement per position per block, aggregate to the block for comparison. Report cold process, inputs, memory and warm times. Enable no library fallback. Any claim of a practical time improvement requires the median **and** the second largest of the 12 paired ratios below 0.95 on both CPUs, plus identical logical work and accuracy. Otherwise report the observed cost and how much external service time or storage is needed to offset it. A strict conditional gain or an independent order-only path warrants further research without a speed claim. The budget is 60 CPU minutes per machine for the empirical comparisons. One additional compiled variant is allowed for a specific bottleneck found in development. No retuning on final results.

### Seeds

Hash the raw 32-byte value followed by the ASCII job definition with SHA-256, using the first eight output bytes as a big-endian unsigned integer. Reserve flat for independent mathematical screens. Keep binary seed material with the raw inputs.

| Stage | SHA-256 |
|---|---|
| pilot | `d776e2b4a64aaa43b1193b33ca2b68f7eec11493874abac127262103fe360eeb` |
| error | `08121f42803e45000b6e43bb5962fc135e7d4b71d3b98c27da841a986a628e60` |
| clock | `acf063a01950a2664c42815a1d1494e06437ce17c09a6f781cd6e6aeb569909d` |
| audit | `9dbf838d9bb1f5078210f22f206574848182df7e5061f18b81d92f489a9f419e` |
| flat | `df4abc77fc810e441cd5d58708a448a9814b33287f314ec2008aaff78fe540b8` |
