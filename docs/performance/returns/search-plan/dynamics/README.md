# Where Does the Model Misjudge a Policy Change?

**Checking only states where the action changed missed almost half of the absolute model correction on Lake and all of it on Contracts.** Even if both policies take the same action at a state, they can visit it with different frequencies or choose different actions later. On Cliff a few rare paths drove large swings between panels.

## Separate the Model Error from the Policy Change

Keep the [frozen actions](../changes/README.md) and [original returns](../README.md). **Budget** compares ordinary search at 8 and 128 visits. **Mix** compares ordinary search and the fitted return plan at 128 visits. For each pair, subtract the old policy's return from the new one's. The correction is this change under true dynamics minus the change predicted by model A. A positive correction means A underestimated the gain or overstated the loss.

For each policy, [compare the dynamics](../../../../../src/rl/mdp/_policy/_comparison.rs) at each state. Use true visits with discount 0.9 and the change in immediate reward and discounted continuation under A for the remaining horizon. Subtract the old policy's contributions from the new ones. These state corrections sum to the model error over 512 decisions. Reversing the models can change which states receive credit.

Each row uses all 256 paired fits, including zero changes and failures. The signed columns give means and standard errors (SE) across fits. The last column divides the sum of absolute state corrections with unchanged actions by the sum across all states and fits, before cancellation. The remaining share belongs to changed actions.

| Task and Panel | Pair | Same Action | Changed Action | Net Correction | Same Action (%) |
|---|---|---:|---:|---:|---:|
| [Lake, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | −0.004437 ± 0.000591 | +0.007651 ± 0.001079 | +0.003215 ± 0.000862 | 47.6 ± 1.6 |
| Lake, first | Mix | +0.000129 ± 0.000391 | +0.001820 ± 0.000830 | +0.001949 ± 0.000673 | 47.0 ± 2.5 |
| [Lake, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | −0.004228 ± 0.000640 | +0.007981 ± 0.001065 | +0.003753 ± 0.000900 | 48.5 ± 1.5 |
| Lake, second | Mix | −0.000624 ± 0.000470 | +0.002728 ± 0.000993 | +0.002105 ± 0.000801 | 44.8 ± 2.4 |
| [Cliff, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | +0.13907 ± 0.13633 | −0.03022 ± 0.04070 | +0.10885 ± 0.14249 | 72.7 ± 20.8 |
| Cliff, first | Mix | −0.00171 ± 0.00080 | +0.03803 ± 0.04074 | +0.03633 ± 0.04074 | 23.0 ± 14.0 |
| [Cliff, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | +0.01259 ± 0.01238 | −0.01365 ± 0.03903 | −0.00107 ± 0.04098 | 37.1 ± 15.0 |
| Cliff, second | Mix | −0.00773 ± 0.00741 | −0.00221 ± 0.00045 | −0.00995 ± 0.00745 | 70.7 ± 7.4 |
| [Contracts, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | −0.22596 ± 0.04116 | 0 ± 0 | −0.22596 ± 0.04116 | 100 ± 0 |
| Contracts, first | Mix | +0.17930 ± 0.03769 | 0 ± 0 | +0.17930 ± 0.03769 | 100 ± 0 |
| [Contracts, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | Budget | −0.21914 ± 0.04115 | 0 ± 0 | −0.21914 ± 0.04115 | 100 ± 0 |
| Contracts, second | Mix | +0.15054 ± 0.03349 | 0 ± 0 | +0.15054 ± 0.03349 | 100 ± 0 |

On Lake the two groups consistently offset each other for Budget. On **31835064**, A predicted +0.04024 and the true change was −0.02602. State 8 alone contributed −0.06785. On Contracts the only choice occurs at the start. Both models know the immediate outcome of choosing a contract. All payment errors occur later at states with just one legal action.

Cliff **31835145** illustrates the two different questions. In the [action comparison](../changes/README.md#inspect-the-largest-changes), changing the decision at state 17 contributed −1.48906 to the true Mix return difference. In the dynamics comparison, A predicted +0.03050 and the true difference was −1.87612. State 29 accounted for −1.89072 of the −1.90662 correction even though both policies went left there. Adding the two attributions would count different effects together.

## Can Independent Data Locate a Large Error?

For Budget, neither policy used observation stream C. Replace true dynamics with the independently fitted C in the same calculation. Select the state with the largest absolute correction under C, breaking ties by lowest index. Abstain if all corrections vanish. Measure the true absolute correction at that state as a share of all absolute corrections. The upper bound picks the largest true row in each fit. **Mix used C for training**, so this independent check only applies to Budget.

| Task and Panel | C Selection (%) | Best Single State (%) |
|---|---:|---:|
| Lake, first | 35.5 ± 1.8 | 44.1 ± 1.3 |
| Lake, second | 34.1 ± 1.7 | 43.0 ± 1.2 |
| Cliff, first | 82.2 ± 11.1 | 83.4 ± 10.3 |
| Cliff, second | 64.4 ± 13.2 | 66.8 ± 12.2 |
| Contracts, first | 59.5 ± 3.5 | 70.0 ± 2.4 |
| Contracts, second | 56.9 ± 3.1 | 68.6 ± 2.0 |

For each ratio r, the first-order SE uses the SE of the per-fit numerator minus r times the per-fit denominator, divided by the mean denominator. Treat these estimates cautiously. Cliff **31834097** alone accounted for 59.8% of the first panel's absolute Budget corrections. C identified state 36 on that fit and state 26 on the second panel's largest error, **31835130**. C also missed large errors. On Contracts **31835000**, C picked state 7 with a true correction of +0.01052. State 8 contributed −1.35049. C abstained despite nonzero true corrections on three Contracts fits per panel.

These results locate model discrepancies retrospectively. No extra observations were collected, no policies were revised, and the benefit of sampling these states remains unknown.

## Recheck Every Fit

The six files pair each seed with its predictions under A (`a`), signed corrections (`same` and `changed`), and sums of absolute corrections (`_abs`). Each pair stores the dominant state (`top`) and its signed correction (`delta`). For Budget, `c_top` and `c_delta` give C's choice and estimate. `at_c` gives the true correction at C's choice. State −1 marks an empty selection and receives zero credit.

```sh
study=crates/bench/compare/budget/return_plan
root=docs/performance/returns/search-plan
python3 -BS "$study/test_dynamics.py"
python3 -BS "$study/dynamics.py" "$root"
```

This checks policy legality, original scores, correction sums, and consistency of the selected rows. It prints the means, uncertainties, largest errors, and worst returns. To verify every field against individual state contributions, [replay both Rust panels](../../../../../crates/bench/compare/budget/return_plan/README.md) and append `--replay "$out"` to the final command.
