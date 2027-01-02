# What 16 Simulator Draws Can Fix

**A perfect choice between the two proposed moves would still leave 76% to 96% of the expected regret.** Within that pair, 16 draws per move added more regret than the critic's ranking errors in all six panels. A more precise comparison can help only when the search has already proposed a better move.

We kept the [search and simulator](../confirm.md) unchanged. P is the recommendation at visit eight, F the final recommendation of the same 128-visit tree. Only a disagreement triggers Draw16. The simulator favored F on a strictly greater sample mean. We then used the known task distributions to calculate how often each move would win across all possible samples. This offline expectation, E16, integrates the declared independent categorical distributions exactly. It still depends on the sampled model, critic, and search trajectory. A seeded run uses a finite random number grid, so the exact expectation over all pseudorandom seeds could differ slightly from this idealized reference.

## Separate Sampling from Ranking

Each task has two new blocks of 32 independent fits with 128 roots per fit. The tables report differences in regret averaged over **all** roots, with one standard error across paired fit means. Positive differences indicate higher regret. The [fixed protocol](protocol.md) defines four references.

* The best move in the pair gives the lowest regret any comparison of P and F could achieve.
* The critic column gives the extra regret from ranking the pair by exact expected simulator returns. Grid returns use a frozen critic at the successor. Contracts samples a payment directly so this error is zero.
* Sampling is the additional regret from using 16 draws per action. Adding this and the critic column to the minimum gives E16.
* The model column separately replaces the true probabilities by the fitted probabilities when ranking expected returns. This holds the proposed actions fixed. It cannot measure how model error changed the original proposals.

| Task | Block | Pair Minimum | Critic | Sampling | Sampling Minus Critic | Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.006172 | 0.000048 | 0.000453 | +0.000405 ± 0.000043 | +0.000764 |
| FrozenLake | 1 | 0.005927 | 0.000042 | 0.000428 | +0.000386 ± 0.000040 | +0.000583 |
| CliffWalking | 0 | 0.030763 | 0.000243 | 0.001069 | +0.000825 ± 0.000125 | +0.000888 |
| CliffWalking | 1 | 0.015353 | 0.000228 | 0.001378 | +0.001150 ± 0.000110 | +0.001936 |
| Contracts | 0 | 0.077833 | 0 | 0.024213 | +0.024213 ± 0.001202 | +0.032875 |
| Contracts | 1 | 0.080609 | 0 | 0.022088 | +0.022088 ± 0.001018 | +0.034606 |

Sampling minus critic exceeded two standard errors in every panel, meeting the descriptive replication criterion. Its mean stayed positive after dropping any one fit. Sampling sometimes helped. In the first CliffWalking block it added 4.813 units of regret on roots where it hurt and recovered 0.436 on roots where it helped. At stream 30, offset 101, the expected simulator ranking favored the optimal P. The fitted probabilities favored F. The actual sample kept P but fresh draws would choose F with probability 39.66%, costing 0.1432 in expectation.

## Compare with Search

The first two differences compare E16 with playing P or F directly. The last column compares the actual seeded Draw16 result with E16. Only Contracts showed a gain against F beyond two standard errors in both blocks. None of the six observed differences between seeded and expected regret exceeded two standard errors.

| Task | Block | E16 | Against P | Against F | Seeded Minus E16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.006674 | −0.002414 ± 0.000210 | −0.000135 ± 0.000094 | +0.000061 ± 0.000079 |
| FrozenLake | 1 | 0.006396 | −0.002452 ± 0.000177 | −0.000034 ± 0.000077 | +0.000036 ± 0.000073 |
| CliffWalking | 0 | 0.032075 | −0.001318 ± 0.000233 | −0.010505 ± 0.008080 | +0.000235 ± 0.000195 |
| CliffWalking | 1 | 0.016958 | −0.002503 ± 0.000306 | −0.001806 ± 0.000269 | +0.000042 ± 0.000210 |
| Contracts | 0 | 0.102046 | −0.053858 ± 0.004676 | −0.008662 ± 0.002914 | −0.000866 ± 0.002013 |
| Contracts | 1 | 0.102697 | −0.051908 ± 0.003797 | −0.012518 ± 0.002680 | −0.000939 ± 0.001944 |

On Contracts the expected number of exact ties was 106.73 among 624 disagreements in block 0 and 96.28 among 575 in block 1. Giving ties to F would reduce mean regret by 0.005057 and 0.003706 respectively. The same change had an absolute effect below 0.00000003 on both grids. Even on Contracts, giving ties to F could do harm. At stream 20, offset 82 in block 0, P was optimal. A tie occurred with probability 21.50%. Switching on those ties would add 0.1645 in expected regret at that root.

## Where the Proposals Fell Short

This additional split was chosen after seeing the results. Separate singletons, larger menus where the recommendations agreed, and changed recommendations. For each group, sum the minimum regret of P and F and divide by all 4,096 roots. The three columns add to the pair minimum before rounding.

| Task | Block | Singleton | Larger Menu, P = F | P ≠ F | Minimum / E16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 0 | 0.001057 | 0.004957 | 0.000159 | 92.5% |
| FrozenLake | 1 | 0.001275 | 0.004460 | 0.000191 | 92.7% |
| CliffWalking | 0 | 0.014302 | 0.015605 | 0.000856 | 95.9% |
| CliffWalking | 1 | 0.005883 | 0.008512 | 0.000957 | 90.5% |
| Contracts | 0 | 0.018500 | 0.050249 | 0.009084 | 76.3% |
| Contracts | 1 | 0.016013 | 0.056915 | 0.007681 | 78.5% |

In CliffWalking block 0, a singleton at stream 16, offset 56 incurred 33.271 in regret. With a larger menu at stream 3, offset 110, the same recommendation at both checkpoints cost 33.006. Neither triggered a simulator comparison. Across all six panels, larger menus with unchanged recommendations contributed the most to the minimum. A [retrospective replay](attribution.md) separates menu exclusion from losses within the menu. A [new panel](rival.md) tests whether a second candidate can improve unchanged recommendations.

## Audit

The [Rust exporter](../../../../../examples/budget/adaptation/confirm/draws.rs) runs the original Draw16 before extracting either law. The [checker](check.py) verifies each reported mean is possible, computes integer multinomial weights for up to 153 distinct count vectors per action and compares two sorted distributions. The [tests](test_check.py) cover cancellation, rounding, strict ties, and malformed inputs. The [protocol](protocol.md#reproduce) gives the commands.

The [index](../../../../../crates/bench/measurements/index.md#budget-menu-draws) retains all 3,628 disagreements. The [costs](../../../../../crates/bench/measurements/samples.md) (`costs.csv`) include 116,096 simulator draws and distinguish extra steps on Contracts. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) includes every paired difference, sums of positive and negative contributions, the largest increases and the range of leave-one-fit-out means. The [exploratory split](../../../../../crates/bench/measurements/samples.md) (`restriction.csv`) counts regret above `1e-9` as a loss and includes ties when computing contributions.
