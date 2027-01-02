# Calibrate Return Plans for Model Search

Use the [tree replay](cross/protocol.md), [final choice](readout/protocol.md), and [depth cap](cap/protocol.md) protocols to isolate changes in allocation, readout, and inference work. The [lookup benchmark](lookup/README.md) checks the cost of evaluating conditional continuation weights in isolation.

Run the [fixed comparison](protocol.md) with the budget example. The ordinary smoke tests check the existing planner against the baseline, inspect the backups of visited edges, and verify a two-decision control with known crossing errors. The two ignored tests collect complete policies and fit-level observations. Run from the repository root.

```sh
(
  set -eu
  study=crates/bench/compare/budget/return_plan
  out=$(mktemp -d)
  cargo test --locked --release -p arbolearn --example budget pooled::return_plan::
  for panel in description confirmation
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::return_plan::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$out/$panel.log"
  done
  python3 -BS "$study/report.py" "$out"
  python3 -BS "$study/check.py" "$out"
  python3 -BS "$study/effects.py" "$out" "$out/changes" --save "$out"
  printf '%s\n' "$out"
)
```

A is ordinary search. AB and AC pool counts before constructing the dynamics. MU and MS fit mixtures for uniform and search behavior respectively. LU and LS choose constants. ES uses the true model for labels and only measures feasibility. The uniform and search policies fix **simulation after the first action** during calibration and scoring. The real planner still selects its own actions.

- `fits.csv` contains per-fit mean costs, weight profiles, and held-out squared errors. The first letter in `U_MS` identifies the scoring policy. The second part identifies the rule. The two gaps compare the mismatched rule with the matched one on the same paths.
- `arms.csv` gives mean returns, mean loss, mean upside, the number of losing fits, and recurrent work per budget. Include the initial rows and the costs of acquiring S and the labels separately.
- `paired.csv` reports arm minus reference for each return. A positive `saved` means less loss. A positive `upside` means more gain from extra visits. `no_long_gain` counts lower losses without a higher J128. Each `_seed` gives the first minimum. Event counts use 1e-9 and estimates use unrounded differences.
- `cases.csv` preserves every budget loss and every regression against ordinary search at either fixed budget. In each hexadecimal mask, bit i from the least significant end corresponds to `first + i`.
- Each `scores-*.csv` gives the paired returns, crossed error gaps, and policy distances for one task and one panel. The [published results](../../../../../docs/performance/returns/search-plan/README.md) include a check that runs without Rust.
