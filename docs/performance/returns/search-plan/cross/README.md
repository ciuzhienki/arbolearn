# What Changes When Search Uses a Learned Return Plan?

**Changing the backups on a fixed tree had a larger mean absolute effect than reallocating visits in all six fresh comparisons.** Cliff had enough variability that the difference was smaller than two standard errors on both panels. The actual policies' average return differences were within two standard errors of zero on every task. These results give no reason to change the default play rule.

## Read Two Policies from Each Tree

The [protocol](../../../../../crates/bench/compare/budget/return_plan/cross/protocol.md) uses the [original calibration](../README.md) and 128 visits per root. A is the ordinary backup. M uses the learned mixture. AA and AM take the greedy action after reading the **same ordinary tree** with A and M respectively. MA and MM repeat the comparison on the tree grown with M. Replay keeps initial predictions, priors, and completed visits fixed. It cannot add missing outcomes. PA and PM use the planner's [play rule](../../../../../src/search/_root/_play.rs) after sequential halving with zero root noise. Greedy readings take the lowest action ID within 1e-9 of the maximum.

Every score is the expected return of a complete policy under true dynamics from reset over 512 decisions with discount 0.9. The direct effect averages AM − AA and MM − MA within each fit. Reallocation averages MA − AA and MM − AM. For the magnitude comparison, take absolute values after these averages and before averaging across fits. The gap is the paired difference in magnitudes.

Each row uses 256 fresh fits. The first panel starts at seed 31843000 and the second at 31844000. Means include all fits. Each standard error is the sample standard deviation across paired fits divided by 16. Counts use a tolerance of 1e-9. The last column counts fits where the direct or reallocation magnitude was larger. The rest tied.

| Task and Panel | Absolute Direct | Absolute Reallocation | Gap | Direct / Reallocation |
|---|---:|---:|---:|---:|
| [Lake, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.006218 ± 0.000505 | 0.000780 ± 0.000139 | +0.005438 ± 0.000500 | 143 / 11 |
| [Lake, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.005394 ± 0.000465 | 0.000659 ± 0.000131 | +0.004735 ± 0.000467 | 145 / 5 |
| [Cliff, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.09123 ± 0.05167 | 0.00054 ± 0.00007 | +0.09068 ± 0.05166 | 153 / 10 |
| [Cliff, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.03860 ± 0.02250 | 0.00162 ± 0.00057 | +0.03698 ± 0.02250 | 149 / 15 |
| [Contracts, first](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.05344 ± 0.01241 | 0.00092 ± 0.00074 | +0.05252 ± 0.01241 | 26 / 0 |
| [Contracts, second](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 0.06808 ± 0.01421 | 0.00537 ± 0.00348 | +0.06271 ± 0.01388 | 28 / 0 |

## Follow the Return to the Played Action

The signed direct effect, reallocation, and play effect sum to PM − PA. The play effect is (PM − MM) − (PA − AA). It can be negative even when the play rule helps both policies. W / L counts gains and losses in PM − PA. Full expansion (DM − DA) uses every outcome in the fitted model with the same critic and compares M against A at a limit of 128 decisions. Its continuation and cost differ from 128 visits.

| Task and Panel | Direct | Reallocation | Play | PM − PA | W / L | Full Expansion |
|---|---:|---:|---:|---:|---:|---:|
| Lake, first | +0.001810 ± 0.000628 | +0.000187 ± 0.000147 | −0.001203 ± 0.000482 | +0.000794 ± 0.000492 | 69 / 48 | +0.003807 ± 0.000684 |
| Lake, second | +0.001332 ± 0.000568 | −0.000022 ± 0.000137 | −0.001124 ± 0.000394 | +0.000185 ± 0.000489 | 46 / 51 | +0.003618 ± 0.000671 |
| Cliff, first | +0.05887 ± 0.05185 | −0.00009 ± 0.00008 | −0.04123 ± 0.02892 | +0.01755 ± 0.03508 | 134 / 24 | +0.07530 ± 0.05501 |
| Cliff, second | +0.01919 ± 0.02260 | +0.00003 ± 0.00058 | −0.02367 ± 0.02160 | −0.00445 ± 0.00670 | 124 / 30 | +0.01141 ± 0.00650 |
| Contracts, first | +0.00302 ± 0.01285 | −0.00092 ± 0.00074 | +0.00352 ± 0.00774 | +0.00562 ± 0.01467 | 13 / 17 | +0.05511 ± 0.02096 |
| Contracts, second | −0.00694 ± 0.01483 | −0.00080 ± 0.00350 | +0.00269 ± 0.00706 | −0.00506 ± 0.01421 | 13 / 14 | +0.03184 ± 0.02291 |

On Lake, the play rule helped A more than M. On Cliff, a few large changes dominated the means. On Contracts, the two rules usually chose the same contract. The worst second-panel fit, **31844175**, lost 1.88384 through the direct effect alone. Full expansion incurred the same loss.

## Check the Interaction and Sign Reversals

The secondary interaction (MM − MA) − (AM − AA) measures how the direct effect changes with allocation. Each disagreement rate counts fits where at least one state's played action differed from the greedy one. The final column counts opposite signs for MM − AA and PM − PA. The [seed lists](../../../../../crates/bench/measurements/index.md#returns-search-plan) also cover reversals between the two orders and under full expansion.

| Task and Panel | Interaction | PA vs. AA | PM vs. MM | Opposite Signs |
|---|---:|---:|---:|---:|
| Lake, first | −0.000098 ± 0.000287 | 43.8% | 4.7% | 14 |
| Lake, second | +0.000123 ± 0.000263 | 48.8% | 5.1% | 10 |
| Cliff, first | +0.00009 ± 0.00013 | 100.0% | 71.9% | 27 |
| Cliff, second | +0.00074 ± 0.00078 | 100.0% | 73.0% | 42 |
| Contracts, first | +0.00185 ± 0.00149 | 1.6% | 2.0% | 1 |
| Contracts, second | +0.00160 ± 0.00700 | 3.5% | 1.2% | 0 |

- On Lake **31844192**, changing the backup lost 0.01546 on the A tree and gained 0.01077 on the M tree. The played policies tied in return.
- The worst Cliff fit in each fresh panel lost about 1.6. On **31843253** the direct contribution was +0.00231 and the play effect was −1.68417. On **31844052** the corresponding values were −1.59157 and −0.04232. Reallocation contributed zero in both. Full expansion gained 1.34081 on the latter fit because A performed worse under full expansion while M retained the same return.
- On Cliff **31844001** the play rule improved A by 58.63 and M by 53.11. Its contribution of −5.52 almost canceled the direct gain of 5.52.

## Verify Coverage and Replay a Failure

All 1,536 old fits reproduced both original played policies and returns. These panels only reconstruct known outcomes. On Cliff [31835145](../../../../../crates/bench/measurements/index.md#returns-search-plan), the +0.01438 direct gain and zero reallocation contribution left the −1.89051 play effect to explain the loss. On [31834008](../../../../../crates/bench/measurements/index.md#returns-search-plan), the direct gain reached 9.49251. The [effect table](../../../../../crates/bench/measurements/samples.md) (`effects.csv`) includes both old panels for every task, with counts and extreme seeds.

Every root action received a visit. Matched replay differed from the original action values by at most 2.14e-14. The [work table](../../../../../crates/bench/measurements/samples.md) (`panels.csv`) gives initial rows per search, mean recurrent rows, and training steps. A uses two observation streams. M also needs a third for labels, the ordinary pilot search, and training paths. Each stream costs 704 observations on Lake, 2,368 on Cliff, and 128 on Contracts. Replaying both backups adds no model calls. Full expansion can stop at the last positive mixture weight.

Each `rows-*.csv` stores all eight returns, their action strings, the fitted weights, work, and replay errors. An arm name in a policy column repeats that earlier policy in the same row. The panel table holds the constant fields. Run the following commands from the repository root. Omit `--fit` to check the archive without printing a fit.

```sh
study=crates/bench/compare/budget/return_plan/cross
root=docs/performance/returns/search-plan
python3 -BS "$study/test_audit.py"
python3 -BS "$study/audit.py" "$root" "$root/cross" --fit Cliff 31835145
```

To compare every field against a fresh Rust replay, continue in the same shell.

```sh
(
  set -eu
  out=$(mktemp -d)
  for panel in description confirmation fresh_a fresh_b
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::return_plan::cross::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$out/$panel.log"
  done
  python3 -BS "$study/audit.py" "$root" "$root/cross" --replay "$out"
)
```
