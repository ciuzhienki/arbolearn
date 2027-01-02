# Sparse Gradients from a Posterior Request

A student and a teacher can **both** supply scores just for the requested slots of the existing posterior sampler. In real arithmetic the expected log-score gradient equals that of full forward KL distillation. Fix the prior and both score functions before sampling. The two score functions use the same positive bounds. The number of paid scores is random and can reach the menu size. Both methods below use at least two lists. The [one-list alternative](single/README.md) has a separate guarantee. It never needs a model normalizer. Rounding model scores to integers, reusing a request after changing the student, or truncating a request changes the problem.

| Calculation after Planning | Work | Storage | Mathematical Status |
| --- | --- | --- | --- |
| [Complete pairs](gradient.md) with [positive scans](scan.md) | O(D²+K) | O(D+K) | Conditional expectation of the symmetric estimator |
| [Ordered flow](ordered.md) with [finite separation](linear.md) | O(B(D+K)) | O(D+K) | Different unbiased estimator with the same sharp bounds |

D is the number of distinct paid actions. K is the list count. B is the number of occupied dyadic ratio intervals, at most 128 with positive u64 scores. Both [error bounds](../fixed.md) are uniform over positive priors and feasible scores, at each fixed floor. The coefficients are signed. They are unsuitable for action selection. These prototypes use a disposable copy of the Rust sources. The public request type and its integer sampling behavior are unchanged. A separate [integer index](guide/README.md) speeds up long batches in the library.

A [joint reply](coupled/README.md) can also cap the number of backward calls at K for even K. This uses the same paid record and a second source of randomness.

For measured costs see the [student fits on new games](coupled/learn/README.md). When the caller needs only a derivative, [Order](erase/README.md) also integrates out the stops and assignments. This saves estimator variance on the reused positions at a higher computation cost.

## Exhaustive and Independent Checks

The [first plan](plan.md) fixes the deterministic grid. The [direct process](absorb.py) branches on actual acceptance decisions and terminal assignments. [verify.py](verify.py) compares it with the [conditional scan](scan.py). All probabilities, off-diagonal weights, expectations and zero sums agreed exactly for 1,080 menus, 35,532 assignments and 20,842 retained records. Of 885 nonzero risks, averaging terminal assignments strictly reduced 87 and increased none. The median ratio was one. Most of the grid uses two actions.

The [second plan](linear_plan.md) compares [direct and separated calculations](ordered.py) on the same records. All conditional gradients agree for the ordered formula. Relative to the symmetric kernel its integrated risk decreased on 395 menus and increased on 418. The minimum, median, and maximum ratios over positive controls were 0.998955, 1, and 1.002049 or less. These observations do not establish a general relative guarantee between the methods. [law.py](law.py) separately checks label and feature moments on 1,795 menus, and 390,625 ordered pairs around the boundaries of all u64 ratio intervals. The largest observed absolute kernel change divided by the squared original contrast was 0.008, below 1/64.

### Two Bias Traps

Dropping the cubic residual gave biased answers on 813 menus. With K=2, counts (1,1), bounds 2..8, student (2,2) and teacher (2,5) the first coordinate bias is −3/7168. Picking symmetric pairs when D≤2 and ordered flow otherwise was biased on 87 menus. With K=2, counts (1,2,3), the same bounds, student (2,5,8) and teacher (8,5,2) the second coordinate bias is 197/27951000. Both algorithms are individually unbiased. D itself reveals information about the lists. Choose the formula before requesting scores. Use realized size to select between implementations of the **same** formula only.

### Rust Validation

See [reproduction and checksums](reproduce.md). The [complete](gradient.rs) and [linear](linear.rs) workers used the same request fields. On 50,595 coordinates their respective maximum absolute gaps from rounded fractions were 2.23e−16 and 3.34e−16 or less. Maximum total mass drift was below 3.53e−16. On 40 designated nonzero near-ties, relative errors were at most 4.45e−16. Both output streams agreed byte for byte between HW4 x86-64 and HW1 AArch64. The [live checks](fixtures.rs) also completed the original requests and compared all subsequent random states. These finite cases do not prove equality of all floating-point computations.
