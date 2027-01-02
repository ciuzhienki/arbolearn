# Does the Prior Hide a Better Move?

**Keep the original readout.** In these archived decisions, removing the prior's direct influence on the final choice sometimes helps on Stations and usually hurts on Tag. It does not explain most of the deficit to the tuned conventional control. This is a retrospective diagnosis of two existing studies. It uses no fresh transitions, model calls, optimization, or confirmation panels.

## What Can Be Recovered

The [recursive search](../recursive/README.md) uses a prior to allocate a tree and a regularized policy to evaluate continuations. The authors of [Recursive Monte-Carlo Tree Search](https://proceedings.mlr.press/v306/howard26a.html) describe this recursion. For positive prior weights on visited actions, [Grill and colleagues, equations 7 and 8](https://proceedings.mlr.press/v119/grill20a/grill20a.pdf) give the reverse-KL policy solution. With normalized prior P, positive coefficient λ, and estimated action value Q in the current player's units, it has the form

```text
π(a) = λ P(a) / (u − Q(a)),     u > max Q.
```

Thus maximizing π/P is equivalent in exact arithmetic to maximizing estimated Q on the covered actions. The [continuous example](../continuous/README.md) already shows why this can differ from the mode. For instance, take prior weights 3 and 1, λ = 1, and estimates 0 and 5/8. At u = 5/4 the posterior is 3/5 and 2/5. The [worker](../segments/layout.rs) chooses its first maximum, which has the lower estimate. The ratio prefers the second action.

The [kernel](../segments/kernel.rs) computes an unnormalized weight by dividing the integer prior weight by a common positive d plus a nonnegative scaled gap. It then divides by a shared mass. Any true maximizer of the **stored child values** has denominator d. No smaller estimate can have a smaller denominator, even if rounding erases its gap. This comparison needs neither exact solution of the mass equation nor a temperature estimate.

The reader recovers each recorded binary64 probability and compares its ratio to its integer weight as a rational number. For maximum relative rounding error e = 2⁻⁵³, each of the two divisions incurs a relative factor between 1 − e and 1 + e. The bounded games have normal positive quotients on the visited support. Every internal maximizer must therefore lie within a factor ((1 + e)/(1 − e))² of the largest observed ratio. The reader retains every such candidate. A unique candidate identifies the winner. It cannot recover all internal values or distinguish every tie. Equal weights with a gap of 2⁻⁶⁰ at λ = 0.25/√32 can give identical half probabilities in either order.

An implementation that needs only a move can compare the signed child values during the existing root maximum scan. Break exact ties by the smallest original action index. This preserves the allocations and all deeper backups. It needs one winning index and no extra transition. Labels and root estimates still require the posterior calculation.

## Archived Decisions

The [first study](../fronts/README.md) retained a full K policy only for the first sampled start per map. The reader uses exactly 576 of 18,432 decisions, covering both scales and budgets. All 576 ratios identify a unique internal winner under the bound. The [fronts table](../../../../measurements/samples.md) (`fronts.tsv`) includes development and validation separately. Each validation cell below uses 48 roots from 48 maps. Entries are **total regret in ticks**, lower is better. C was chosen on the original development set. The original K choice was 0.25 in all four cells.

| Task | Budget | C | Mode at 0.25 | Ratio at 0.25 | Mode at 1 | Ratio at 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 32 | 1 | 8 | 12 | 18 | 10 |
| Tag | 128 | 1 | 5 | 6 | 7 | 5 |
| Stations | 32 | 15 | 18 | 15 | 24 | 15 |
| Stations | 128 | 23 | 18 | 18 | 14 | 17 |

For example, Tag map 3770770718 at state 1011 and budget 32 covered all four actions. The mode at 0.25 played action 2 for −8 ticks. Action 1 had a larger ratio but earned −10. The exact values score choices only after the readout. Changing the scale also changes deeper estimates, so comparisons across scales cannot isolate the final decision.

The [hardware study](../waves/protocol.md) retained host probabilities at 0.25 for all roots. The reader checks that the one-root and 64-root rows repeat the start of the 1,024-root batch and uses each decision once. Each line below describes a single map. Reusing a map across budgets and sharing a map across starts do not give independent replications. These results concern the host policy. They do not benchmark a different GPU kernel.

| Map | Budget | C | Mode | Ratio | Better Roots | Worse Roots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag A | 32 | 46 | 132 | 137 | 16 | 25 |
| Tag B | 32 | 64 | 146 | 183 | 15 | 30 |
| Tag A | 128 | 9 | 45 | 50 | 4 | 8 |
| Tag B | 128 | 13 | 69 | 69 | 13 | 11 |
| Stations A | 32 | 249 | 440 | 432 | 22 | 11 |
| Stations B | 32 | 220 | 329 | 322 | 27 | 27 |
| Stations A | 128 | 224 | 343 | 332 | 7 | 2 |
| Stations B | 128 | 245 | 270 | 259 | 15 | 14 |

Only one of 8,192 decisions is ambiguous. At Tag B state 1634 with budget 32, actions 1 and 2 have equal integer weights and identical recorded probabilities. Their true returns are −8 and −6. The smaller-index ratio choice gives the table entry. Reading internal Q directly could yield total regret from 181 to 183. Both outcomes are worse than the mode.

A useful decomposition is

```text
mode regret = missed coverage
            + (ratio regret − missed coverage)
            + (mode regret − ratio regret).
```

The final term can be negative. Across the 2,019 fully covered Stations starts at 128, these terms total 0, 569, and 22 ticks. The control incurred 462. Changing the final choice recovers 22 of the 129 excess ticks on these starts. On Tag A at 32 the ratio lost seven ticks at its worst root. A better estimate of the continuation or a different allocation remains a separate question.

## Verification

Use Python 3.11 or newer. Run either archive command alone or supply both options together. Missing records are errors.

```sh
g=crates/bench/compare/compute/parallel/readout
python3 -BS "$g/test_review.py"
python3 -BS "$g/report.py" --fronts "$fronts_records"
python3 -BS "$g/report.py" --waves "$waves_records"
```

The reader checks the recorded digests, posterior normalization, positive support, root allocations, and selected modes. It rebuilds the hardware maps' public prior weights and integer optimal values. The [waves table](../../../../measurements/samples.md) (`waves.tsv`) and the fronts table split each total into full and partial support where present. The `all` row includes both. Counts of improvements, losses, and losses of four ticks compare the ratio with the mode. A severe change spans at least a quarter of a positive true action range. The two Q regret columns bound totals across all possible internal winners. The final fields identify the first worst paired change. No table is an independent test of a change to the default.
