# Validation before measuring speed

The [mass proof](certificate.md) fixes the hypothesis and the estimator. Verify the [joint algorithm](joint.md) and [signed outputs](endpoints.md) before timing. These are deterministic mechanism checks without hyperparameter selection. A sampled agreement rate cannot replace equality of probabilities.

## Exact arithmetic

Take all 1,080 menus of [the previous grid](../verify.py), including zero counts, equal bounds, ratios near one and u64 limits. Include the additional fresh cases below. Given a fixed initial known subset containing a terminal, compare every possible discovery block and both accepted labels under two processes. One absorbs self-loops on individual tickets. The other draws only visible labels and solves at most two hidden hits per gap. Enumerate all such subsets of the positive support, even if a particular K cannot start with that subset. A disagreement in **any** joint mass or a nonunit total blocks the algorithm.

Check the unconditional law against the common uniform formula. Sum over pooled terminal sets and the first two lists on every menu, retaining all label pairs. On the remaining lists equality of the conditional law is the criterion. As a deliberate error, after a first hidden hit continue straight to the visible event. Find an exact test where this changes an outcome. Erasing a repeated ticket entirely should also fail.

Enumerate the two-list update, the exact probabilities of the four products in the edge race and their first and second moments. The edge race must use at most 16 trials in expectation. Compare the expected update with the full normalized gradient. For even K test the complete conditional gradient compressed at K/2 slots per sign. Check conditional means, counts, zero total and second moments on the stored records. Include menus with more paid slots than backward slots, where a heavy coordinate stays fixed, and an agreement with different score scales. Compare with the raw signed pair and uncompressed gradient on the same information. Preserve signed coefficients. Do not use them as action probabilities.

Additional cases all use K=2 and 4. Use counts and scores in original slot order.

| Counts | L,H | Student | Teacher |
|---|---|---|---|
| 2,5,1,1 | 1,7 | 1,7,4,2 | 6,2,1,4 |
| 5,1,1,1,1 | 1,8 | 2,4,6,2,7 | 7,1,2,4,3 |
| 1,1,1,1,1 | 2,9 | 5,6,7,8,9 | 2,4,6,8,9 |
| 1,1,3 | 1,3 | 1,2,3 | 3,2,1 |

### Rust implementation

Use a disposable library copy. Cross the two CPUs HW4 and HW1. For each chosen test stream, require byte agreement of paid indices, ordered joint pairs, signed endpoints, magnitudes and final random states with a separate Python rank interpreter. Quantify floating magnitude error relative to rounded fractions. Target ≤ 6e−16 relative, exact signs and exact structural zeros. Compare invalid inputs and a valid call on the same plan, check prior restoration and ensure the ordinary sampler is unaffected.

Use deterministic seeds 0 through 15 on every exact case. Add static prefixes with D≥16, repeated and zero counts, ceiling bounds, adjacent u64 products and skewed masses. Include 65,536 slots. First run correctness in isolation. Permit implementation repairs with the same targets and report all failures. Time, memory and learner results have separate budgets. No product change follows automatically.
