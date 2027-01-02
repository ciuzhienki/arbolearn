# When One Survivor Is Enough

**Stopping at the last elimination saved 23.61% of recurrent model rows and preserved all 1,536 depth choices.** Continuing to score the winner still reduced prediction error in all six task and budget groups. Use the shortcut when the decision alone matters.

## Same Winner, Different Evidence

The [depth study](../calibration.md#choose-a-depth-with-a-sampled-root) compares eight limits from 1 to 128 in powers of two. On FrozenLake, slippery CliffWalking, and Contracts we ran both selection rules at budgets of 64 and 256 trials. One rule scores the chosen action with a verifier. The other scores the accuracy of all ordered action gaps. Each trial runs 128 search visits. Four equal shares of the trial budget go to eight, four, two, and finally one candidate.

For each task, rule, budget, and fit, we ran one complete selection and another that stopped at the [sole surviving slot](../../../design/continuous.md#eliminate-candidates-between-rounds). Both returned the same depth on every pair. Across 128 fits per condition we used 184,320 of 245,760 trials and 14,589,249 of 19,099,355 recurrent rows. These counts exclude initial predictions and task generation. They do not measure wall time. The separate replay of seed 511000 matched on all 12 comparisons including the six original 256-trial results.

The check reads the surviving slot without changing the search. **Several candidates can remain with just one pending request** when a round is partial or other requests have returned. A caller can resume the outstanding requests. A caller that discards them loses the remaining scores and skips any simulator errors or side effects. Keep evaluating for labels, numeric reports, or an exact replay of a shared simulator or random stream. The depth example seeds each trial separately.

## Reallocate the Same Budget

For the action objective we also kept two competitors until the final readout or split all trials equally across eight. All three schedules use the same draws by visit index. They can differ in the earlier rounds. Reducing the initial budget or replacing a seeded cutoff tie with a first-maximum readout can change the decision.

Each row pairs 128 fits. The savings columns count recurrent rows avoided by early exit relative to complete singleton selection. The MSE column compares the **same** singleton's estimated score before and after the final uncontested trials, against its verifier mean on 64 fresh problems. The last columns measure a **different allocation**, keeping two competitors instead of one. They use the chosen action's true value with optimal continuation on the fresh problems. Every ± gives one sample standard error of paired differences across fits.

| Task | Trials | Action Rows Saved | Gap Rows Saved | MSE Reduction | Changed Depth | True Value Change ± SE |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 64 | 23.01% | 24.94% | 38.59% | 48 | +0.000017 ± 0.000053 |
| FrozenLake | 256 | 22.91% | 25.07% | 14.72% | 51 | +0.000043 ± 0.000032 |
| CliffWalking | 64 | 23.24% | 21.96% | 36.10% | 46 | +0.000185 ± 0.000157 |
| CliffWalking | 256 | 21.53% | 22.38% | 17.86% | 64 | +0.004070 ± 0.004041 |
| Contracts | 64 | 26.12% | 25.08% | 38.03% | 45 | +0.001384 ± 0.002323 |
| Contracts | 256 | 25.75% | 23.48% | 39.91% | 53 | +0.000378 ± 0.001819 |

None of the six mean decision gains exceeds 1.4 standard errors. This leaves the relative quality uncertain. Fit 21960127 accounts for 99% of the net gain on CliffWalking at 256 trials. On Contracts at 256, fit 21960051 moved from depth 32 to 1 and lost 0.11488. Compared with equal allocation, keeping two helped Contracts at 64 trials by 0.02833 ± 0.00454 but used 26.93% more recurrent rows across screening and 64 fresh decisions.

## Pendulum with Six Elite Places

The [controller experiment](../continuous.md#spend-equal-rounds-on-successively-smaller-sets) trains 12 generations of 48 proposals on 192 episodes per generation. We compared survivor floors of 6, 12, and 48. The first two schedules give the remaining twelve proposals seven visits each. With 48 episodes left, one schedule locks in six elites and gives them eight more episodes each. The other gives all twelve four more episodes each before selecting six.

After an informative cutoff, replacing the final 48 scores of the six survivors changed the evidence and preserved the full optimizer state in a deterministic check. This relies on equally weighted elites. Scores can matter for learned weights or for deciding whether an otherwise tied generation supplies any information.

Each fit evaluates its final center on 64 common fresh starts. Phase starts share a seed within each elimination phase. Indexed starts share a scenario by visit number across schedules. The optimizer draws proposals in both cases. We average the two changes **within each fit** before estimating uncertainty.

| First Fit | Fits | 12 vs 6 ± SE | Losses | 12 vs 48 ± SE | Losses |
|---|---:|---:|---:|---:|---:|
| 21950000 | 256 | +4.64 ± 1.10 | 87 | +9.22 ± 1.67 | 99 |
| 21951000 | 256 | +4.81 ± 1.23 | 100 | +4.13 ± 1.68 | 99 |
| Both | 512 | +4.73 ± 0.82 | 187 | +6.67 ± 1.19 | 198 |

Against six survivors, both start schemes lost on 95 fits. Fit 21950077 lost 120.99 on phase starts and 33.77 on indexed starts. The average gain supports this comparison on Pendulum. One elite fraction on one task cannot establish a general rule of twice as many survivors as places.

## Check the Archive

The [64-trial](../../../../crates/bench/measurements/index.md#budget-halving) and [256-trial](../../../../crates/bench/measurements/index.md#budget-halving) tables use fits 21960000 through 21960127. Each fit `s` starts screening at seed `512*s` and verification at `512*s+256`. The prior calibration uses 510000 through 510063. The extra rows for 511000 reproduce the original costs only. Numeric suffixes give survivor floors. `calls` and `test_calls` count screening and fresh recurrent rows. `early` and `gap_early` count rows through the decisive cutoff. `prefix` and `estimate1` record the winner's score before and after the uncontested phase. Each [initial](../../../../crates/bench/measurements/index.md#budget-halving) and [repeat](../../../../crates/bench/measurements/index.md#budget-halving) Pendulum row contains all six scores.

From the repository root, the [standard-library script](../../../../crates/bench/compare/budget/halving/report.py) recomputes the results from those four tables. The second command extracts **all 218 adverse depth comparisons and 857 adverse Pendulum comparisons**. Each comparison identifies its control and start scheme. A fit can occur more than once.

```sh
python3 -B -S crates/bench/compare/budget/halving/report.py
python3 -B -S crates/bench/compare/budget/halving/report.py --losses > losses.csv
```

## Repeat the Rust Runs

The [experiment patch](../../../../crates/bench/compare/budget/halving/replay.patch) adds temporary example drivers. It keeps the [current depth selector](../../../../examples/budget/plan.rs) on its streaming submission path. The tail test reads the completed visit count before consuming the root and compares the selected depth with and without early stopping.

Use a clean checkout. The commands compare the reconstructed tables with the archived AArch64 CPU runs and remove the patch on exit. Keep the raw output if numerical differences on another platform need investigation.

```sh
(
  set -eu
  study=crates/bench/compare/budget/halving
  archive=docs/performance/budget/halving
  raw=$(mktemp -d)
  echo "$raw"
  git apply --check "$study/replay.patch"
  git apply "$study/replay.patch"
  trap 'git apply -R "$study/replay.patch"' EXIT
  cargo run --locked --release -p arbolearn --example halving_k -- 21960000 128 > "$raw/depth.csv"
  HALVING_FIRST=21960000 HALVING_FITS=128 cargo test --locked --release -p arbolearn --example budget tail_panel -- --ignored --nocapture > "$raw/tail.log"
  cargo test --locked --release -p arbolearn --example continuous scoring_only_the_six_elites
  for first in 21950000 21951000
  do
    for starts in phase indexed
    do
      HALVING_FIRST=$first HALVING_FITS=256 HALVING_STARTS=$starts cargo test --locked --release -p arbolearn --example continuous selection_budget_panel -- --ignored --nocapture > "$raw/$first-$starts.log"
    done
  done
  python3 -B -S "$study/report.py" --collect "$raw" "$raw/replay"
  for table in "$raw"/replay/*.csv
  do
    diff -u "$archive/$(basename "$table")" "$table"
  done
)
```

For a single fit, supply its seed and count 1 to `halving_k` or set `HALVING_FIRST` and `HALVING_FITS=1` for the ignored tests. The archive collector requires both complete panels.
