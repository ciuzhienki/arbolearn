# Should Smaller Backup Corrections Reduce the Prior's Weight?

**Keep the current play rule.** The candidate passed three of six new comparisons. It recovered most of the return lost in two earlier Cliff cases, yet on both new Cliff panels it introduced more losses than it prevented. On Lake it sometimes made an existing loss worse. The results give no reason to change the default search.

## Separate the First Prediction from Its Correction

The [earlier study](../README.md) found two Cliff fits where the same prior outweighed a smaller Q difference after learning. This can happen even when the scale stays fixed. At a decision with first prediction V, a lambda backup changes the reward to `reward + discount × (1 − lambda) × V` and the continuation multiplier to `discount × lambda`. Applying that backup to V cancels lambda. Only the change from V carries the smaller multiplier. The [search residual](../../../../../../src/search/_backup.rs) uses a prediction and the nearest decision above it, so a later correction can shrink without a corresponding change in the residual.

The [frozen candidate](../../../../../../crates/bench/compare/budget/return_plan/readout/response.md) keeps the allocation and the actions tied for most visits. On each such action we compare three values.

- F applies the root transition to the first child prediction. At a chance node that prediction is the expected return under the fitted outcome probabilities.
- M is the completed action value in the tree grown with the learned mixture.
- `A*` replays ordinary backups on **those same mixed visits**. The [inspection callback](../../../../../../crates/bench/compare/budget/return_plan/readout/response.rs) replays both sets of backups in one traversal so we can check M too. Ordinary pilot play AP supplies a separate control.

Let D(X) be the population standard deviation of X − F across the visit leaders. We subtract the common change before measuring its size. For a nonzero `D(A*)` the candidate MD uses `r = min(1, D(M) / D(A*))` and ranks by `scale × M + r × ln(prior)`. If the denominator vanishes, or the ratio reaches one, we retain mixed play MP. A smaller weight can favor a higher Q over a higher prior. It cannot recover a move that lost its visit lead.

The [prior](../../../../../../examples/budget/pooled.rs) uses the same fitted dynamics and critic as F. Its log odds and the first prediction therefore share errors. D measures the size of a correction within this fitted model. It gives no calibrated uncertainty for the prior or for the error in the final action ranking. A missed outcome can leave both predictions wrong. For two leaders the ratio compares only the absolute differences between their corrections. It loses the sign of each difference. A small denominator can also make the ratio sensitive to rounding.

## Evaluate Complete Policies

Every root with a choice received 128 visits. All comparisons use expected returns from reset under the true dynamics for 512 decisions with discount 0.9. The six earlier panels serve only as diagnostics. The new panels start at 31849000 and 31850000. Each row below pairs 256 fits, with sample standard errors across fits. A loss is a shortfall greater than 1e−9. Average shortfall includes zeros.

The replacement screen requires a mean difference MD − MP of at least −2 paired standard errors on every task and new panel. Against AP, both MD's loss count and mean shortfall must be no greater than MP's. The comparison concerns a readout of a fitted backup. It cannot establish that ordinary search should adopt that backup.

The first two counts show changed actions and affected fits. Wins and losses compare MD with MP. The arrows show how switching from MP to MD affects losses and mean shortfall against AP.

| Task and Panel | Actions / Fits | MD − MP ± SE | Wins / Losses | Losses vs. AP | Mean Shortfall vs. AP | Pass |
|---|---:|---:|---:|---:|---:|---|
| [Lake, first](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 3 / 3 | +0.000008 ± 0.000008 | 1 / 0 | 51 → 51 | 0.001884 → 0.001876 | Yes |
| [Cliff, first](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 136 / 74 | −0.000723 ± 0.000120 | 10 / 64 | 27 → 33 | 0.000898 → 0.000991 | No |
| [Contracts, first](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 2 / 2 | −0.001145 ± 0.001059 | 0 / 2 | 10 → 10 | 0.030937 → 0.030937 | Yes |
| [Lake, second](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 3 / 3 | −0.000010 ± 0.000024 | 2 / 1 | 49 → 48 | 0.001567 → 0.001577 | No |
| [Cliff, second](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 143 / 78 | −0.000522 ± 0.000520 | 12 / 66 | 27 → 34 | 0.003291 → 0.002874 | No |
| [Contracts, second](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 1 / 1 | +0.002144 ± 0.002144 | 1 / 0 | 21 → 20 | 0.050494 → 0.048351 | Yes |

On **Cliff**, MD prevented 5 and 6 losses against AP, but introduced 11 and 13. The first panel failed all three checks. The second failed only on frequency. A single recovery of 0.12533 on seed 31850011, where MD restored AP's decisions at states 13 and 19, exceeded the entire reduction in total shortfall. The worst losses relative to MP on the two panels were 0.00792 on 31849145 and 0.01492 on 31850245. Both policies still beat AP on those fits.

On **Lake**, the second panel failed only on mean shortfall. A further loss of 0.00551 on 31850106 outweighed the recovery of 0.00274 on 31850026 and a smaller gain on 31850090.

On **Contracts**, every change produced a tie with AP. MD gave up gains of 0.02304 and 0.27009 on 31849002 and 31849103, then recovered 0.54876 on 31850198. Just three fits changed across both panels, so passing gives little evidence of an advantage.

## Revisit the Four Cliff Cases

These cases motivated the candidate. None of their complete policies caught up to AP. The [action evidence](../../../../../../crates/bench/compare/budget/return_plan/readout/evidence.py) also checks the earlier visits, priors, M values, and scale for each of their 148 mixed roots.

| Seed | State | Prior Weight | Changed Actions | MD − MP | MD − AP |
|---|---:|---:|---:|---:|---:|
| [31835145](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 17 | 0.48239 | 5 | +1.86142 | −0.01471 |
| [31843253](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 14 | 0.33838 | 2 | +1.59890 | −0.08296 |
| [31844052](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 15 | 0 | 0 | 0 | −1.63389 |
| [31844001](../../../../../../crates/bench/measurements/index.md#returns-search-plan) | 24 | 0.76870 | 0 | 0 | −0.00506 |

On **31835145**, up and right each had 48 visits at state 17. Right minus up started at +0.04256 in F. On the same visits, ordinary replay changed that difference by −0.55725 and M changed it by −0.26881. This left M favoring up by 0.22625. The original log prior advantage of 1.11351 for right still won at scale 3.96532. Reducing that advantage moved the final margin for right from +0.21636 to −0.36001. On **31843253**, the same mechanism recovered up at state 14. The [single-state checks](../../../../../../crates/bench/measurements/index.md#returns-search-plan) show why correcting one move and switching a complete policy have different effects.

On **31844052**, all mass was on the first step. F, M, and the prior agreed on right at state 15. Even zero prior weight left the ranking intact. On **31844001**, the risky left action at state 24 had only 16 visits. Both readouts kept up. The only disagreement between AP and MP was at state 10, where MD retained MP's action.

## Check the Record

All 4,608 repeated fits matched the earlier AP, MP, MQ, and MV policies, returns, and inference counts. The 3,072 fits with [crossover records](../../cross/README.md) also matched MA, the training work, and the mixture weights. The [independent checks](../../../../../../crates/bench/compare/budget/return_plan/readout/response.py) reproduced 36,864 returns from 6,144 fits within 1.14 × 10⁻¹³. The 1,223 records of root actions cover all 1,082 changed decisions and the other 141 roots in the four diagnostic fits.

Across 100,352 roots the Rust run compared 409,600 actions. The discrepancy was below 1.8 × 10⁻¹⁵ for the first prediction and below 2.9 × 10⁻¹⁴ for mixed replay. Replay traversed 12,172,497 edges with no additional calls to the evaluator.

The [panel summaries](../../../../../../crates/bench/measurements/index.md#returns-search-plan) give inference work, the number of replayed edges, mean prior weight, action changes, affected fits, and every avoided or new loss against AP. The [paired differences](../../../../../../crates/bench/measurements/index.md#returns-search-plan) include every loss against MP and AP. The greedy controls use mixed Q over all actions (MQ), mixed Q among leaders (MV), and ordinary replay over all actions on the mixed tree (MA).

Each `rows-*.csv` file retains one row per seed. Earlier controls come from the [readout](../README.md) and [crossover](../../cross/README.md) archives. A policy cell stores `return:actions` or the name of an earlier arm in the fit. The `weight` field sums r across roots. The `traces` field covers all changed decisions and all 148 mixed roots from the four diagnostic fits. Each root starts with the state, play scale, and r. Its action groups give the ID, visits, prior, F, `A*`, and M in stored order. Use `--fit` to decode a row or omit it to check the entire archive.

```sh
study=crates/bench/compare/budget/return_plan/readout
root=docs/performance/returns/search-plan
archive="$root/readout/response"
python3 -BS "$study/test_response.py"
python3 -BS "$study/response.py" "$root" "$archive" --fit Cliff 31835145
```

To verify against a fresh Rust run, continue from the repository root in the same shell.

```sh
(
  set -eu
  out=$(mktemp -d)
  for panel in original fresh_a fresh_b
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::return_plan::readout::response::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$out/$panel.log"
  done
  python3 -BS "$study/response.py" "$root" "$archive" --replay "$out"
)
```
