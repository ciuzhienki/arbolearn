# Calibrate a Candidate Set for One Search

Use `CandidateCalibration` when a one-step score for every legal move is already available and the aim is to retain at least one verifier optimum. In three finite tasks, the resulting search used fewer recurrent rows on average than the [mask for safe switches](../adaptation.md#adapt-the-candidate-set). **It also excluded the true optimum more often in every task.** The one-step greedy action itself had lower mean regret on both grids when averaging over the four budgets. Contracts benefited from further search.

The [depth comparison](depth.md) measures both gains and losses on all roots. It charges for the pilot search and checks the same limits on new fits. The [discounted tail experiment](tail.md) preserves the existing tree and checks how often different depth limits choose the same wrong action.

The [independent draws](confirm.md) test a change of action against the earlier choice on three tasks. They also reproduce a rounding error that could turn equal success counts into a spurious change of action. The [sample mean comparison](means/README.md) measures the cost of rounding once and counts the ties broken by incremental updates. The [cached estimates](checks/README.md) compare two ways to check a proposed change without extra simulation. One missed fall can make the earlier choice costly too.

The [draw experiment](draws/README.md) integrates over the possible outcomes of sixteen draws and separates candidate coverage, critic error, and sampling noise. It also tests a different challenger on independent fits.

## Choose the Calibration Target

Let `q` be the frozen one-step scores and `y` the independent verifier labels in the same legal slot order. Take the forecast gap to the best predicted verifier winner.

```text
m = max(q) − max(q[a] for a with y[a] = max(y))
```

This is the smallest radius around the forecast maximum that retains a verifier winner. A correct greedy choice gives zero. Otherwise the [switching score](../calibration.md#calibrate-a-whole-search) includes this gap plus a positive verifier gain. Applying the same rank to the same calibration roots therefore produces a mask contained in the switching mask. Both methods round the stored radius outwards. Compare the forecast gap directly with that radius.

[`CandidateGuard`](../../../../crates/validation/src/search.rs) exposes a radius and `candidate_mask`. Map the retained slots back to legal actions. Give all retained actions positive prior support and enough visits to offer every one. A singleton can use the direct one-step choice. Use `SearchGuard` separately to assess switches or bound the potential gain from more search. Calibrating both procedures at the same risk provides a separate marginal guarantee for each.

## Held-Out Protocol

The pilot used historical roots. Before the new runs we fixed the following design and checks.

* Use [the same fitted tasks](../adaptation.md#price-of-calibration), risk 0.1, and zero root noise. Number FrozenLake, CliffWalking, and Contracts from 0 to 2. For task `i` and stream `j` from 0 through 31, set `base = 0x6d65_6e75_0000_0000 + 1000000 * i + 4096 * j`. Add offsets 0 through 63 for prior fitting, 256 through 382 for calibration, and 1024 through 1151 for testing. Fit the predictor, critic, and verifier on separate samples per root. Keep truth out of the controllers.
* Compare the two calibrated masks, budget-adaptive halving, and direct greedy play on every root. Average paired changes equally across budgets 8, 16, 32, and 128. Compute one standard error from the 32 independent fit means for each task. Calibration and future roots must be exchangeable under the fixed rule.
* Require matching one-step scores and tie choices, nested radii and masks, complete retained support, equal results for equal masks, no budget overruns, and zero recurrent inference for forced moves.
* Require the mean fraction of budget saved to exceed two standard errors on each task. Flag verifier coverage more than two standard errors below 90% or mean regret more than two standard errors above the switching mask. These are descriptive checks. Keep all results and inspect large losses.

## Results

All mechanical checks passed. Both masks used the same 127 calibration roots per fit. Each task had 4,096 test roots. Columns with two entries give the switching mask followed by the candidate mask. Savings divide the difference in recurrent rows by the visit budget. The comparison excludes the shared initial prediction and one-step forecasts. The one-step graph check is extra diagnostic work. These counts do not measure elapsed time.

| Task | Mean Width | Singletons | True Optimum Retained | Budget Saved ± SE | Change in Regret ± SE |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 3.45 → 2.80 | 148 → 793 | 4,070 → 3,952 | 14.03% ± 1.01% | −0.000223 ± 0.000054 |
| CliffWalking | 2.58 → 2.17 | 1,519 → 1,958 | 3,987 → 3,884 | 10.63% ± 0.76% | −0.000534 ± 0.000124 |
| Contracts | 3.69 → 2.09 | 188 → 1,352 | 4,090 → 3,912 | 28.42% ± 1.31% | −0.008282 ± 0.001288 |

Candidate masks retained a verifier optimum on **89.43% ± 0.52%**, **89.40% ± 0.60%**, and **91.36% ± 0.47%** of roots respectively. Both grids fell below 90% without triggering the diagnostic. The guarantee is marginal over calibration and one new root. Among the 793 FrozenLake singletons, 314 excluded every verifier winner. True optima use a tolerance of `1e-9`. Verifier ties use exact equality.

The [budget table](../../../../crates/bench/measurements/samples.md) (`menu-summary.csv`) reports regrets, rows, visits, and maximum tree depth in edges including chance nodes. The column `direct` gives mean one-step regret. The differences `delta`, `vs_adapt`, and `vs_direct` subtract switching, adaptive, and direct regret respectively from candidate regret. At 128 visits, 656 FrozenLake roots used **more** recurrent rows. Across budgets the changes relative to direct greedy play were +0.000555 ± 0.000136, +0.003730 ± 0.001917, and −0.082756 ± 0.004043. The experiment measures one decision per root.

### Where the Savings Came From

On the same records, grouping by which roots became singletons accounts for most of the work saved. The 645 additional FrozenLake singletons, 439 CliffWalking singletons, and 1,164 Contracts singletons contributed **97.19%, 99.97%, and 100%** of the respective savings. Among roots with fewer candidates and at least two left, the maximum depth rose by 0.33, 0.37, and 3.44 edges on average. In Contracts those 2,152 roots saved no recurrent rows and accounted for 75% of the mean reduction in regret.

### Check the Rank on Fresh Samples

The two grid results below 90% prompted a separate check. At risk 0.1, fitting on 127 roots selects rank 116. Under exchangeable sampling the corresponding marginal retention probability is at least `116 / 128 = 90.625%`. We fixed the following check before drawing new samples, leaving the original analysis unchanged.

Use 128 fresh streams per task and replace the base constant by `0x7365_745f_0000_0000`. Keep the calibration and evaluation offsets above. Compare each rate with the rank bound using a warning threshold of three standard errors across streams. This check uses one-step forecasts and verifier labels only. [The recorded counts](../../../../crates/bench/measurements/index.md#budget-menus) give **14,859**, **14,852**, and **14,847** hits out of 16,384 each. The corresponding rates were 90.69% ± 0.33%, 90.65% ± 0.32%, and 90.62% ± 0.31%. None triggered the warning.

Using the last 127 roots for calibration and the first 128 for evaluation instead gave 91.75% and 91.87% on the original grid samples. This shows sensitivity to the partition. It reuses the same roots. For each original and new stream, take the first and last 128 roots separately. Within each window fit on all but one root and test the omitted root, rotating through all positions. Across 960 windows the grids always retained 116 winners and Contracts retained 116 to 120. These overlapping windows check the rank calculation without establishing independence.

## Why a Smaller Set Can Lose

The [362 losses](../../../../crates/bench/measurements/index.md#budget-menus) include every task, seed, and budget with more than `1e-9` additional regret over the switching mask. **259 still retained a true optimum.** The table counts those under `reallocate`. Among the remaining losses, `proxy_hit` counts cases retaining a verifier winner and `proxy_miss` counts the others.

Each diagnostic rerun keeps the mask and prior fixed. In [the audit](../../../../examples/budget/audit.rs), `Run::rows` separates the contributions to Q on the completed tree. Run `Trial::configured` again with either `Intervention::dynamics` or `Intervention::values` enabled to replace the fitted transition model or critic with its true counterpart.

* At FrozenLake seed `7882828171572262006`, narrowing three moves to two kept action 2, the best real choice. Both searches evaluated 16 rows. The maximum depth rose from three edges to four, and the recommendation changed to action 3, losing 0.114.
* At Contracts seed `7882828171574188182`, narrowing four moves to three increased visits to action 4 from 16 to 54 at budget 128. Its estimate rose from 5.615 to 5.980 toward a fitted value of 6.188. The true value was 4.390. Action 4 overtook the correct action 3 and lost 2.480. Correcting either dynamics or the critic reversed the choice.
* At CliffWalking seed `7882828171573245585`, the only retained action was 0. Excluding action 1 cost 0.361 at 128 visits. Correcting both models after pruning could never recover that action.
* The two masks at CliffWalking seed `7882828171573188245` retained actions 0 and 3. Both chose 0 at 32 visits and lost 33.040 by choosing 3 at 128. The fitted model reduced the true gap to 0.023. At 64 visits per move the continuation choices reduced the two estimates by 0.761 and 0.597, enough to reverse their order. Correcting dynamics restored action 0. Correcting the critic alone left the loss unchanged.

## Separate Width from Budget

The 362 width losses above compare masks at one visit budget. The `reallocate` label records retention of an optimum. It does not identify why play changed. Increasing visits from eight to 128 under a fixed candidate mask hurt **683 of 12,288 roots**. At 310 of these roots the two masks were identical. At another 303 the masks differed but gave the same moves at both budgets. Only 46 of the 683 were also width losses at 128 visits.

The [paired replay](../../../../examples/budget/adaptation/causes.rs) keeps the original masks and priors. Each column counts how many selected losses remain above `1e-9` after changing **both** arms. Maximum Q changes only the readout on the completed trees. The depth cap reruns both searches at the smaller original maximum depth in edges, including chance edges. Dynamics substitutes the true transition and reward model. Critic substitutes optimal state values. The last two columns combine the corrections without and with the cap.

| Contrast | Losses | Maximum Q | Depth Cap | Dynamics | Critic | Both | Both with Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Width, optimum retained | 259 | 141 | 221 | 11 | 109 | 11 | 11 |
| Budget, identical masks | 310 | 266 | 39 | 95 | 247 | 96 | 4 |
| Budget, narrower mask | 373 | 342 | 45 | 97 | 322 | 116 | 7 |

Of the other 103 width losses, 97 were unavoidable once the mask was fixed. Even the best remaining move could not match the original wider search's decision. At cliff seed `7882828171573245585`, correcting dynamics at 128 visits closed the gap by making the wider search choose the same wrong move. Maximum Q shows a similar pitfall. It closed 75 budget gaps, but in 64 of them the new 128-visit choice still lost to the original eight-visit choice.

The cap left eight-visit regret unchanged on every budget loss. It left 19 of 80 losses on FrozenLake, 41 of 377 on CliffWalking, and 24 of 226 on Contracts. Summing positive losses separately within each task, 23.8%, 72.7%, and 6.1% of the original damage remained. Cliff seed `7882828171573188245` still lost 33.040 at depth three. All 212 losses remaining after both model corrections without a cap came from CliffWalking.

A cap changes allocation as well as depth. These overlapping comparisons cannot assign unique shares of blame. They also omit roots where the original change helped or tied. Keep the defaults unchanged.

## Replay

Run these commands from the repository root. The [paired experiment](../../../../examples/budget/adaptation/menus.rs) produces 147,456 rows, including the direct choice alongside each search. Preserve seeds as integers.

```sh
cargo run --release --example budget -- --menus > menus.csv
```

Run the recorded losses through both policies and compare chosen moves, candidate counts, recurrent rows, and regret.

```sh
cargo test --release --example budget replay_candidate_losses -- --ignored
```

Rebuild both sets of losses and the paired interventions with no external case list.

```sh
cargo test --release --example budget replay_menu_causes -- --ignored --nocapture --test-threads=1 > replay.log
sed -n 's/^.*menu_cross,//p' replay.log > replay.csv
```

Read consecutive `first` and `last` rows as a pair. For width the order is switching then candidate. For budget it is eight then 128 visits. The `equal` flag compares the two masks at that root. A zero `cap` marks a forced move with no depth comparison. The seven columns from `support` through `readout` sum to the actual regret on each tree. The `q` column gives regret for maximum Q. Restricting those same estimates to the last mask gives `trimmed`. Subtract the first `q` from the first `trimmed` to isolate deletion under that readout. Compare the last `q` against the first `trimmed` to measure the remaining effect of rerunning the search.

```sh
python3 -B -S - <<'PY'
import csv

with open("replay.csv") as f:
    rows = csv.DictReader(f)
    pairs = list(zip(rows, rows, strict=True))
for group in ("width", "1", "0"):
    chosen = [(a, b) for a, b in pairs if
              (b["kind"] == "width" and group == "width" and float(b["support"]) <= 1e-9)
              or (b["kind"] == "budget" and b["equal"] == group)]
    fields = "regret q capped dynamics values both capped_both".split()
    print(group, [sum(float(b[k]) - float(a[k]) > 1e-9 for a, b in chosen) for k in fields])
PY
```
