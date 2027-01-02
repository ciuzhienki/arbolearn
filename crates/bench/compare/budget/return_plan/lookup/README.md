# Replay the Conditional Return Lookup

The [recorded timings](../../../../../../docs/performance/returns/search-plan/lookup/README.md) can be checked with Python's standard library alone. Run from the repository root.

```sh
study=crates/bench/compare/budget/return_plan/lookup
python3 -BS "$study/check.py" docs/performance/returns/search-plan/lookup
python3 -BS -m unittest discover -s "$study"
```

## Run a Fresh Comparison

[Prepare the source](prepare.py) from this checkout. The [probe](probe.rs) keeps the previous full scan as an independent reference. It takes the plan, horizons, weights, and current lookup from the [library](../../../../../../src/rl/returns/_adaptive.rs). To isolate the shortcut it also derives a control that always sums the suffix below the limit. Only the generated file goes to `rustc`. The probe needs no changes to the library, public constructors, or extra dependencies.

```sh
(
  set -eu
  study=crates/bench/compare/budget/return_plan/lookup
  out=$(mktemp -d)
  python3 -BS "$study/prepare.py" > "$out/probe.rs"
  rustc --edition 2024 -C opt-level=3 "$out/probe.rs" -o "$out/probe"
  "$out/probe"
  "$out/probe" time 64 24 > "$out/rows.csv"
  python3 -BS "$study/check.py" "$out/rows.csv"
  printf '%s\n' "$out"
)
```

The first run checks both alternatives against the original scan, comparing the bits of each probability. It includes queries around powers of two, irregular limits, subnormal weights, signed zeros, and the largest platform index. On the recorded 64-bit build, 300 limits and 48 weight patterns per limit gave 4,593,600 comparisons per alternative. The fresh run uses the current source. Changes to the shape of the plan or methods can also require an update to the extraction step.

The timing run starts from seed 589301. For each case it builds one synthetic plan and 4,096 query depths. Each depth is one plus the remainder of a random word divided by the case's query ceiling. Warm up the three methods with two passes each. Time 64 passes per sample. The timer includes lookup and accumulation. Compare the bits of the four totals after each block. Keep every block.

The 24 rounds each start at a pseudorandom case and cycle through all 12 cases. For case index `i` in the published order, select row `(round + i) % 4` of the schedule `ONSC`, `NCOS`, `CSNO`, `SOCN`. Each arm occupies each position six times. The [checker](check.py) verifies each group and recomputes the table. Given the published directory it also verifies the original byte stream and printed results. Given fresh timing rows it prints the new results.
