# Can One Packet Supply a More Precise Label?

**Reversing the positive groups preserves the mean and reduces variance. The practical gains fell short of the [registered criterion](protocol.md).** Neither candidate improved root mean square error by 20% on any primary comparison. Keep the variance identity and stop timing work on these two reductions. The generation law and the terminal label limit the improvement available from reordering.

## What Was Tested

Use the [same packet](../race/README.md), without further predictions. First returns the label of the first successful group, integrating the success tickets. Ends averages that label with its counterpart from the other end. Share draws tickets for fractional group scores and spreads weight uniformly among the successful groups. Positive groups can be reordered because the stopping event depends only on total length. Keep the final zero or overrun in place. [The proof](proof.md) gives an exact identity, a stronger guarantee for binary products, and counterexamples for other order changes.

The primary comparison uses one fresh prior proposal for any positive residual. Both Group and Split can have different mean policies. [Group](../proposals/README.md) pools repeated actions, while Split knows the support and prior. Budgets match on the maximum number of return slots. At rate 2, a single packet uses 12.579 of 32 slots and 14.772 of 128 slots on average. Group uses all 32 and 128 respectively. The ratio of 128 to 14.772 exceeds eight. At rate 16 and cap 128 the packet uses about 120. Proposal counts also differ. These comparisons do not rank methods at equal numbers of issued predictions or equal time.

| Candidate / Reference | All 60 | Unequal 48 | Binary 36 |
| --- | ---: | ---: | ---: |
| Ends / First | 48 / 12 / 0 | 38 / 10 / 0 | 29 / 7 / 0 |
| Share / First | 29 / 7 / 24 | 29 / 7 / 12 | 29 / 7 / 0 |
| Share / Ends | 19 / 17 / 24 | 19 / 17 / 12 | 19 / 17 / 0 |
| Ends / Group | 0 / 0 / 60 | 0 / 0 / 48 | 0 / 0 / 36 |
| Share / Group | 0 / 0 / 60 | 0 / 0 / 48 | 0 / 0 / 36 |
| Ends or Share / Split | 1 / 0 / 59 | 1 / 0 / 47 | 1 / 0 / 35 |

Count smaller, tied, and larger error at tolerance 10⁻¹⁰ for all positive caps. Unequal removes Tied. Binary also removes Noise. The same input laws occur repeatedly. No significance test applies. With an exact prior on overrun, Ends and Share each beat Group in 25 of the 60 cases. Even then the largest relative reduction from First remains below 15%.

## Which Error Matters?

| Case | Rate | Cap | First | Ends | Share | Group | Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Even | 2 | 32 | 0.4436 | 0.4088 | 0.3971 | 0.0941 | 0.0609 |
| Noise | 2 | 32 | 0.4084 | 0.3845 | 0.4448 | 0.1036 | 0.0589 |
| Rare | 2 | 128 | 0.1991 | 0.1761 | 0.1698 | 0.0325 | 0.0059 |
| Rare | 16 | 128 | 0.9638 | 0.9638 | 0.9638 | 0.4765 | 0.0539 |

The largest reductions for Ends and Share were 11.6% and 14.8% on Rare at rate 2 and 128 slots. With the same rare action at rate 16, the probability of selecting it remains about 3.15%. The proposals and the mean law are unchanged. On Noise at rate 2 and 32 slots, Share adds 2.74 independent uniform tickets per packet on average. Sampling these successes costs precision. On binary inputs Share needs no such draws.

The [terminal variance bound](proof.md#a-limit-on-precision) explains a limit at small rates. With a sampled terminal, two labels of positive mass and fixed finite rate, reordering cannot remove that error floor, even for fractional products. At high rates the bound can be small and a packet may run out of capacity without reaching a useful proposal. The [joint integration](proof.md#integrating-both-sources-of-randomness) removes ticket noise. Its guarantee concerns label error. It gives no guarantee for the most likely action. Repeating independent packets is a different allocation of the budget.

## Reproduce

From the repository root with Python 3.11 or later, run

```sh
d=crates/bench/compare/compute/parallel/exchange
python3 -BS "$d/test_exchange.py"
python3 -BS "$d/compare.py"
python3 -BS "$d/compare.py" --summary
```

The [comparison](compare.py) computes the finite distributions and checks the earlier law. It reads only the [compact fixed references](../../../../measurements/samples.md) (`../proposals/group.tsv`). Each output row includes both errors, expected draws for both fallback choices, success ticket draws, and issued predictions. A draw from the final label, if required, is separate. The summary reports the greatest relative reduction in error and the count reaching 20%. Its final column counts the most unequal laws won at both larger caps by any one rate. The [tests](test_exchange.py) branch directly on all orders and tickets of small streams and compare both label moments and work.
