# How little must the learner retain?

## Contract

Take the [same K geometric lists](../gradient.md), known total count P, bounds L,H with 0<L≤H and two functions m,x fixed before planning. D is the number of distinct paid labels. Keep their prior counts and scores. Can we compute an unbiased log-score gradient, with at most the risk of the existing conditional estimator, from their **first appearance order alone**? Require exact equivalence in expectation for every finite menu, including K=2. Allow one or more different objectives using the same wave. No winner draws, unpaid scores, explicit H/L ticket expansion, saved generator history or exponential table of subsets. A new implementation may be independent of the library.

Compare the [existing conditional mean](../scan.py), the mean after dropping the cuts between nonterminal lists, the mean after also discarding all terminal multiplicities given the terminal support, the mean after discarding the terminal support, then a fully unordered reference only on small cases. Preserve the ordering law of the actual planner. Clearly distinguish synthetic conditioning from recovering the sampler's particular hidden events. Require a positive polynomial recurrence for the crossed coefficients. Require first and second moments of terminal counts rather than an assumption of independent terminal assignments.

### Tests and decision

Use all [existing exact fixtures](../verify.py) and six additional cases with repeated, concentrated, alternating, vanishing and tied weights, K up to six. Enumerate independently by the [acceptance process](../absorb.py). Every compressed probability, off-diagonal ordered pair mass and derivative must agree as fractions. Verify all unconditional means and each weak risk ordering at fixed menus. Use uncompressed squared coordinate error, then the optimal conditional second moment with ⌊K/2⌋+1 coordinates. Require a strict gain over the existing estimator in both measures on some nonconstant menu. Report every tie. Use deliberately independent terminal assignment and a uniform split as falsification controls. Include a complete menu check where the gradient is deterministic given the set and a different example where retaining only the set still leaves sampling error.

The enumeration budget is 30 CPU minutes on HW4, one correction per diagnosed issue and no random selection. Adjust only the slowest large cases if exhaustive enumeration would exceed that budget, documenting the loss before evaluation. Keep a separate precision and cost plan before measuring a compiled version. No comparisons with already opened learning results to choose or modify the current game study. Continue as a research method if the correctness tests pass and it removes a real input dependency. Timing, utility and integration into the library remain separate decisions.

The complete-menu diagnostic concerns variance of a conditional estimate given that paid set. The exact dense derivative may differ even when all labels happen to be known. Include a check of whether substituting the dense derivative only then would introduce bias. Use the following six extra fixtures. Rows list counts, K, bounds, m and x.

```text
3 2 1      | 5 | 1 5 | 4 2 1     | 1 2 4
13 1       | 6 | 2 9 | 2 9       | 9 2
5 2 3 1    | 3 | 1 4 | 1 4 1 4   | 4 1 4 1
2 0 7      | 4 | 3 9 | 3 3 6     | 4 8 8
3 1 1      | 4 | 1 6 | 2 2 6     | 2 2 1
1 2 3      | 2 | 4 4 | 4 4 4     | 4 4 4
```
