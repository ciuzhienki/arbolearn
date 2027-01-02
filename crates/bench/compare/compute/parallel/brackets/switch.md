# Integer Check of the Switch Thresholds

This independent check follows the [supplement](protocol.md) on Switch at penalty 1/4. It was added after the results. It checks the real arithmetic recursions separately from the agreement of the recorded floating point runs. From the repository root, use Python 3.11 or newer with its standard library.

    python3 -BS crates/bench/compare/compute/parallel/brackets/switch.py

No archive is required. The [script](switch.py) checks every integer count through four updates of each affine method and through the matching stage limit for Jacobi. It can reject a count when even the lower endpoint of the interval for the probability error bound exceeds the threshold. Otherwise it checks both states at every decision. The output gives selected intervals rounded outwards to 18 decimal places. Threshold tests use integers before this rounding.

| Horizon | Method | Updates | Revised Probability Bound | Largest Absolute Execution Error |
| ---: | --- | ---: | ---: | ---: |
| 512 | Newton | 4 | 1.89819e−8 | 1.78862e−9 |
| 512 | Jacobi | 71 | 1.07788e−5 | 8.17637e−7 |
| 512 | Jacobi | 72 | 8.52113e−6 | 4.45099e−7 |
| 2,048 | Newton | 4 | 9.38999e−6 | 1.50525e−6 |
| 2,048 | Jacobi | 77 | 1.22877e−5 | 1.07706e−6 |
| 2,048 | Jacobi | 78 | 9.99125e−6 | 1.10939e−6 |

The closest passing bound lies in $[0.000009991245000132,0.000009991245000133]$. At both lengths Jacobi qualifies within the stage limit, yet needs more than the 11 updates the work budget allows. Both original Newton bounds fail at 2,048. The last two rows show how passing a tighter test can coexist with a small increase in execution error. Execution uses the entire randomized policy. It is reported separately from the values read out by the planner.

## Enclosures

Represent each center and radius in units of $2^{-192}$. For successor difference $x$, let $u,v$ be the positive roots of $(x\mp 1/2)^2+1/16$ respectively. The difference map is $D(x)=b(t)+(v-u)/2$. The two action gaps are $x-1/2$ and $-x-1/2$. At gap $d$ the probability of action one is $1/2+d/(2(1/4+\sqrt{d^2+1/16}))$.

The map, each raw payoff, and each probability have derivative magnitude at most one. Flooring the roots and dividing adds at most two grid units to each raw or difference radius and three to a probability radius. For the derivative $D'$ the two quotients divide by roots at least 1/4. Each loses at most four units from the root and one from division. The half difference costs at most one more unit. The script allows eight. Since $|D''|\le2$, an input radius $r$ adds at most $2r$ more. All affine solves use direct backward substitution. In $D(x)+g(x)(y-x)$, the true slope has magnitude at most one, so charge the radii of both inputs plus the slope radius times the absolute center difference. The same split works for executing a policy because the true transition weights form a probability distribution.

Write $R_j=|x_j-D_j(x_{j+1})|$ for $1\le j<H$. Here the transition coefficient and gap multiplier are both one. The revised raw bound is $\sum_j R_j$ and the original is $\sum_j jR_j$. The respective probability bounds are $\sum_j R_j$ and $4\sum_j R_j$, each capped at one. The new value and probability bounds agree before capping, so the probability limit of $10^{-5}$ suffices to test both. Ambiguous threshold or sign tests stop the check.

The ranking depends on the tolerance. At 512 steps Jacobi first qualifies at the stage ceiling. Raising the probability limit to $1.08\times 10^{-5}$ would let update 71 clear the probability test. At 2,048 steps a limit of $9\times 10^{-6}$ would exclude four Newton updates. These are sensitivity calculations. All reported decisions keep the registered thresholds.
