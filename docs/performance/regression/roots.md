# Root Allocation and Readout

These measurements separate the cost of assigning visits, reading training targets, and looking up one edge. The [live reports and uneven batches](../../performance.md#live-reports-and-uneven-batches) cover searches with outstanding requests.

The [comparison of sampled and discrete roots](readout/README.md) separates reads that need a prior from those that need only counts or scores.

The [exact mean comparison](sample-totals.md) measures storage and readout for sampled roots and shows when rounding a model after each observation can change the next decision.

## Partial Halving Packets

The [halving allocator](../../../src/search/_root/_quota.rs) used to scan every survivor for each visit left after whole rounds. It now collects the least-visited edges in one pass. For packets spanning several rounds it finds the highest affordable count and compares scores only for the remaining visits. Edge order still breaks ties. The reusable buffer holds one index per candidate, so its size follows the candidate cap.

We compared the old and new paths with Rust 1.100.1 at optimization level 3 and one code generation unit. Both hosts matched the per-visit reference in 25,344 packet comparisons, including partial returns, blocked edges, and delayed elimination. Each timing run measured 31 block means. We alternated build order across ten pairs. The table gives the median of the ten before/after ratios for each statistic. A ratio above one is faster.

In the six cases below, each call through the public API constructs a fresh one-decision game with uniform priors, supplies the root prediction and routes one packet to terminal children. The timings include backup. There is no neural inference.

| Candidates | Visits | ARM64 Median | ARM64 P95 | `x86_64` Median | `x86_64` P95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 1.00× | 1.01× | 1.02× | 1.03× |
| 16 | 2 | 1.07× | 1.06× | 1.00× | 0.80× |
| 16 | 7 | 1.13× | 1.12× | 1.10× | 1.01× |
| 128 | 37 | 2.91× | 3.00× | 2.65× | 2.64× |
| 1,023 | 128 | 13.54× | 12.92× | 13.97× | 13.80× |
| 4,096 | 256 | 30.51× | 29.41× | 30.43× | 44.15× |

At 128 candidates and above every pair favored the new path on both machines. Small x86-64 cases varied widely. For 16 candidates and two visits the median ratios ranged from 0.55× to 1.98× and the P95 regressed. Timing just allocation on 4,096 candidates and 256 visits gave median speedups of 91.70× on ARM64 and 99.22× on x86-64.

The [focused probe](../../../src/search/_root.rs) repeatedly allocates a packet on an unchanged root. It covers four opening moves in Othello and 4,096 candidates with random draws or complete ties. It reports median and P95 over 31 block means in nanoseconds per packet.

```sh
cargo test --release --lib --no-default-features --features search -- throughput_of_partial_halving_packets --ignored --nocapture --test-threads=1
```

### Completing Uneven Rounds

The current [round calculation](../../../src/alloc/_halving.rs) bounds the minimum visit count by the integer average of the active counts after adding the packet. The phase quota also limits the bound. If every active edge is already at or below that level, the packet can raise all of them to it. Otherwise the bound narrows the binary search. Packets that fit on the least visited edges skip this calculation.

A separate comparison ran 38 existing cases and 58 additional cases with the same compiler settings. The three builds used per-visit selection for the remaining visits (`old`), the packet allocator above (`packet`), and the packet allocator with the average bound (`mean`). All three produced identical allocations and visit counts for the 96 workloads on both machines. Each of six runs used a different order of the three builds.

The [paired measurements](../../../crates/bench/measurements/index.md#regression-roots) give `packet` time divided by `mean` time for the median and P95 of 31 block means in each run. For each row below we took the geometric mean across cases within a run, then the median across runs. The CSV also gives each case's median ratio of `old` to `mean` times in `old_over_mean_med` and `old_over_mean_p95`.

| Workload | Cases | ARM64 Median | ARM64 P95 | `x86_64` Median | `x86_64` P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole rounds plus one visit | 14 | 1.219× | 1.211× | 1.347× | 1.295× |
| One edge behind by one visit | 7 | 1.073× | 1.073× | 1.206× | 1.263× |
| One cancellation, others complete | 5 | 1.064× | 1.064× | 1.067× | 1.143× |
| Every eighth request cancelled | 5 | 1.094× | 1.091× | 1.194× | 1.335× |
| One cancellation, others pending | 10 | 1.094× | 1.092× | 1.050× | 1.154× |
| All five groups | 41 | 1.127× | 1.124× | 1.214× | 1.247× |
| Public calls including setup and backup | 18 | 1.011× | 1.009× | 1.130× | 1.095× |

The cancellation groups in the table used a budget of `64W` for width `W`. After withdrawing one request, `cancel-one`, `pending-one`, and `pending-side` all had `W - 1` placed visits and asked for two more. Only `cancel-one` completed the other requests. `Spill::Root` held surplus visits on pending paths in `pending-one`. `Spill::Lateral` left no holds in `pending-side`. Allocation times cover proposed visits. Routing can place fewer. The `cancel-wave` cases withdrew every eighth request starting with the first and asked for one more visit than they withdrew. The five additional `admit-retry` cases used a separate budget and reopened just one slot at an elimination. They skipped the bound.

On ARM64 the average bound improved both statistics in all six runs for each of the 41 cases. The four public calls with one cancellation were nearly unchanged at 1.003× and 0.999×. The synthetic delayed cut with lagging counts (`admit-lag`) fell to 0.934× and 0.945×. Against the earlier `old` build, the ten pending cases still had median speedups of only 0.915× to 0.957×. On x86-64 even the 33 allocation cases that bypassed the calculation varied from 0.938× to 1.681× across runs. Treat small differences there as inconclusive.

The following commands recompute the 41-case result from the recorded ratios and check the current allocator against visit counts and cancellation behavior. The focused timing probe above covers fresh roots only.

```sh
python3 - <<'PY'
import csv
from statistics import geometric_mean, median

with open("docs/performance/regression/halving.csv") as stream:
    rows = list(csv.DictReader(stream))
cases = {"plus-one", "plus-seen", "hole", "cancel-one", "cancel-wave", "pending-one", "pending-side"}
for host in ("aarch64", "x86_64"):
    group = [r for r in rows if r["platform"] == host and r["operation"] == "allocate" and r["case"] in cases]
    assert len(group) == 41
    for stat in ("med", "p95"):
        ratios = [geometric_mean(float(r[f"{stat}_{i}"]) for r in group) for i in range(1, 7)]
        print(host, stat, round(median(ratios), 3))
PY
cargo test --release --lib --no-default-features --features search -- \
  bulk_rounds_fill_the_largest_affordable_level_without_passing_the_quota \
  partial_packets_match_single_visits_with_frozen_scores \
  cancelling_a_pending_visit_reopens_one_admission_without_crossing_the_cut
```

## Reading a Retained Root

The [prior comparison](priors.md) covers both ordinary inputs and scores far enough apart to lose a small action probability before normalization.

The [readout probe](../../../src/search/_outcome/_target_tests.rs) visits either 16 or all 4,096 legal actions under a uniform prior. It measures labels from `targets_with_cost()`, reports with visits and values from `evaluate_tree()`, and `audit_action()` against the known best move. Sparse reads sort touched edges into stored order. Dense reads scan in that order directly. Only prior updates need a column of model weights. The combined `training_targets()` always returns the full policy. Search and action selection finish before timing. The median and P95 summarize the mean cost per read in 32 blocks of 32 calls.

```sh
cargo test --release --lib --no-default-features --features search -- throughput_of_combined_training_targets --ignored --nocapture --test-threads=1
```

In a separate ARM64 comparison with nonuniform priors, both builds used sparse labels. The baseline scanned every action for reports and audits. We checked outputs byte for byte and alternated build order across ten pairs. At 4,096 actions and 16 touched edges, each run timed 31 blocks of eight reads. Median paired speedups were 106.6× for visit reports, 38.4× for prior reports and 132.5× for audits. With all actions visited at widths 63, 129 and 512, visit reports took 2.1% to 2.7% less time. At eight actions they were nearly unchanged and prior reports took 1.1% longer. Combined targets took 0.4% to 0.6% longer on the four dense roots.

## Querying Behavior Probabilities

The [policy guard](../../../src/rl/control/_guard.rs) needs the probability of every legal action, including actions missing from a search. The [root calculation](../../../src/root/_selection.rs) groups proposals for the same action in slot order and includes every slot in the denominator. When either list has at most 16 entries, it adds directly to the output. Larger rows use a hash table. A deterministic search rule assigns all mass to the recorded move.

The [public API probe](../../../crates/bench/examples/behavior.rs) times a complete query on a stored decision. It excludes search, inference, and the guard itself. The [paired results](../../../crates/bench/measurements/index.md#regression-roots) cover 11 menus with four-byte actions and 11 separate menus with 32-byte actions and permuted queries. Each build ran 31 blocks per case. For each of eight pairs, `med_1` through `med_8` and `p95_1` through `p95_8` give the original time divided by the new time for the median and P95 of the block means. Odd pairs ran the original first. The `_ns` columns give separate medians across runs. The sampled menus use `distinct_sampled` physical actions. The dense and tree menus have a distinct label for every slot.

Here are the median paired ratios for sampled planning. Each cell gives the median ratio followed by the P95 ratio. Larger values mean faster queries.

| Action Bytes | Slots | Distinct Actions | Queries | ARM64 | `x86_64` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 257 | 257 | 1 | 1.17× / 1.16× | 0.99× / 0.92× |
| 4 | 257 | 257 | 3 | 2.16× / 2.11× | 2.51× / 2.49× |
| 4 | 257 | 257 | 257 | 48.86× / 50.27× | 43.05× / 44.11× |
| 4 | 257 | 31 | 31 | 10.69× / 11.05× | 8.28× / 7.76× |
| 4 | 31 | 31 | 257 | 14.15× / 14.29× | 9.98× / 9.81× |
| 32 | 131 | 41 | 4 | 2.30× / 2.27× | 3.65× / 3.55× |
| 32 | 103 | 103 | 103 | 7.48× / 7.52× | 16.78× / 16.71× |
| 32 | 1,237 | 139 | 139 | 18.33× / 16.49× | 55.39× / 43.51× |

Five adapters (`sampled`, `pooled`, `fixed`, `leaf`, and `tree`) previously scanned the whole policy for each query. Both statistics improved in 216 of 220 comparisons across adapters, menus, and machines, including all 110 for 32-byte actions. The four exceptions were single queries on x86-64. The two controls also showed regressions. On ARM64 the existing dense path took 1.52 µs instead of 1.35 µs for two queries on 257 slots. With 32-byte actions, 79 queries on 11 slots took 1.32 µs instead of 1.17 µs. The deterministic path added about 3 nanoseconds for one query on that machine.

Sharing the same projection function across adapters let the ARM64 compiler inline the hash operations. With separate identity closures, the dense control on 257 slots and 257 queries took 8.50 µs. It took 6.20 µs with shared projections and 7.16 µs in the original run. Build layout can affect small differences. The recorded runs used one binary per action width. The example now includes both widths.

### Repeating the Comparison

The [control patch](behavior-control.patch) restores the original production paths on a temporary copy of the source. The example checks each row against scalar queries, including repeats, absent actions, and empty queries. Compare the output bits across builds, treating both signs of zero as equal.

```sh
work=$(mktemp -d)
mkdir "$work/control" "$work/current"
cp -R src "$work/control/"
patch -p1 -d "$work/control" < docs/performance/regression/behavior-control.patch
build_behavior_probe() {
    rustc --edition 2024 -O -C codegen-units=1 --crate-name arbolearn --crate-type rlib \
        --cfg 'feature="rl"' --cfg 'feature="search"' "$1/src/lib.rs" -o "$2/libarbolearn.rlib"
    rustc --edition 2024 -O -C codegen-units=1 crates/bench/examples/behavior.rs \
        --extern "arbolearn=$2/libarbolearn.rlib" -o "$2/probe"
    "$2/probe" > "$2/rows"
    "$2/probe" --wide >> "$2/rows"
}
build_behavior_probe "$work/control" "$work/control"
build_behavior_probe . "$work/current"
cmp "$work/control/rows" "$work/current/rows"
```

For timings, run both executables with `--bench`, then with `--bench --wide`. Alternate their order across pairs.

## Greedy Table Backups

A single Q table can read the first maximum directly, including the sign of a tied zero. With two tables, `Argmax` needs just one lookup in the second table. The selector keeps the first tie in legal order. Both `GREEDY` and `Elite(1)` still average the second table's values across all ties. All paths check the legal set.

The [table probe](../../../crates/bench/examples/q_table.rs) checks 468 cases across 13 widths, nine rules, forward and reverse legal orders, and two table densities. Each case reports the bits of an expectation and two update targets. All outputs agreed across both builds on ARM64 and x86-64 with Rust 1.100.1. The timing runs used existing tables and learners. The sparse table stores only the two endpoints and multiples of 11 among the legal actions.

The [paired results](../../../crates/bench/measurements/index.md#regression-roots) cover the expectation (`expected`), single and double updates, and two controls. The controls use two tables with shared ties (`shared`) or a fixed uniform policy (`fixed`). Each cell below gives the speedup for a Double Q update at the median and P95. Each of eight alternating process pairs contributes one ratio of old to new time per statistic, using 31 blocks per process. The table reports the median of those ratios.

| Legal Actions | Stored Actions | ARM64 | `x86_64` |
| ---: | :--- | ---: | ---: |
| 3 | All | 1.35× / 1.32× | 1.30× / 1.30× |
| 16 | All | 1.52× / 1.51× | 1.42× / 1.40× |
| 17 | All | 1.47× / 1.43× | 1.44× / 1.43× |
| 257 | All | 1.54× / 1.55× | 1.46× / 1.55× |
| 257 | Sparse | 1.57× / 1.57× | 1.46× / 1.48× |
| 1,021 | All | 1.57× / 1.57× | 1.50× / 1.49× |

Double Q improved both statistics in all 48 ARM64 pairs. On x86-64 the median improved in 44 pairs and P95 in 46. Small differences varied across runs. The x86-64 single update at 1,021 actions had a ratio of 0.98× at the median. The fixed control at three actions had ratios of 0.96× and 0.92× on that machine.

Apply the [control patch](q-table-control.patch) to a temporary copy and compare the bits. For timings, run each executable with `--bench` and alternate their order.

```sh
work=$(mktemp -d)
cp -R src "$work"
patch -p1 -d "$work" < docs/performance/regression/q-table-control.patch
build_table_probe() {
    rustc --edition 2024 -O -C codegen-units=1 --crate-name arbolearn --crate-type rlib \
        --cfg 'feature="rl"' "$1/src/lib.rs" -o "$work/libarbolearn.rlib"
    rustc --edition 2024 -O -C codegen-units=1 crates/bench/examples/q_table.rs \
        --extern "arbolearn=$work/libarbolearn.rlib" -o "$work/$2"
    "$work/$2" > "$work/$2.rows"
}
build_table_probe "$work" before
build_table_probe . after
cmp "$work/before.rows" "$work/after.rows"
```

## Reading One Edge

The [inspection probe](../../../src/search/_outcome/_graph_tests.rs) reads a root with 4,096 actions in ascending order after 64 visits. With `edges().find(...)`, the iterator builds the view of each edge it passes. [`edge(action)`](../../design/interface.md#inspecting-the-graph) scans only the contiguous action list before building one view. When the caller knows the position in stored order, `edge_at(index)` uses the offset directly.

| Action or Position | Iterator (`ns`) | By Action (`ns`) | By Position (`ns`) |
| ---: | ---: | ---: | ---: |
| 0 | 26 | 14 | 13 |
| 2,048 | 12,044 | 700 | 14 |
| 4,095 | 24,614 | 1,388 | 14 |
| 4,096 (absent) | 24,618 | 1,364 | 9 |

Times are medians of eight samples of 10,000 lookups each, alternating the order on a pinned CPU with Rust 1.100.1. The actions here are `u16` values. The cost of equality depends on the game. In a general node, the prior order can differ from the action order.

```sh
cargo test --release --lib -- cost_of_single_edge --ignored --nocapture --test-threads=1
```
