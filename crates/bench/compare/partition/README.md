# Cost of Separating the Finite Solver

Keep the direct action scan in [the solver](../../../mdp/src/solve.rs). Across 24 fixed workloads the geometric mean time for a complete warm solve fell by 28.3% on an Arm Neoverse N1 and by 15.1% on an Intel Core i7-10875H. Both results compare the revised implementation with the former single library, which **already used** the [permanent winner certificate](../compute/width/screening/permanent/README.md). Do not multiply these ratios by the earlier screening gains.

## Decision

The [initial split](initial.md) made complete solves slower on both [hosts](../../measurements/hardware.md). We inspected the generated Arm instructions and chose [one correction](correction.md) before observing any times on the second panel. The [revised matrix](matrix.md) passed its adoption criteria. Both matrices include the alternative solvers and every test case.

| Host | Initial / Former | Revised / Former | Revised Control / Former | Largest Revised Case Ratio |
|---|---:|---:|---:|---|
| HW1 | 1.0523 | 0.7167 [0.7154, 0.7179] | 0.9999 | 0.9468 on `queue` |
| HW4 | 1.0222 | 0.8494 [0.8457, 0.8532] | 1.0009 | 1.0012 on `sparse` |

The control repeats the former implementation. The [protocol](protocol.md) averages log ratios equally over fixed cases within each seed. A costly solve has the same weight as a cheap one. The intervals resample the 16 seeds within each run. Nine cases have the same reference results across seeds. These intervals do not cover new tasks, operating systems, toolchains, or thermal conditions.

- On the revised panel the largest individual ratio across seeds and cases was 0.9852 on HW1 and 1.1184 on HW4. The initial HW4 panel had one `cutoff` seed at 1.2366. All observations entered the calculation. The case threshold applies to the geometric mean across seeds.
- The gain depends on how many complete scans remain. On `thin` the revised ratios were 0.448 and 0.672. On `stock` they were 0.945 and 0.985. The revised default still took about 9.4% of the dense solver's time on `stock`. The optional one-step screen ran about 6.6 times as fast as the default on `outlier`.
- Each host and panel recorded 19,200 timed segments with 89,600 complete solves. Total timed work fell from 56.55 to 48.85 seconds on HW1 and from 96.01 to 92.14 seconds on HW4 across all five arms. Different seeds and sessions prevent a causal comparison of these totals. The paired comparisons within each panel support the decision.
- Building the revised libraries took 20.99 seconds for Arm and 19.31 seconds for x86, including the environment library. The matching monolithic builds took 19.60 and 18.19 seconds. These are single runs, both on HW4. Build order was fixed. Neither memory savings nor cold startup improvements were tested.

## What Stayed Equal

Every candidate must return the same value bits, action indices, sweep count, and residual bits before timing. The [driver](build.py) also compares transition tables and runs directed tests and 4,032 differential solves per build. The records store one reference output per group. Equality of the other arms relies on assertions in the executable. The two architectures agreed on all 768 reference rows, including the order of the cases.

The [independent calculation](reference.py) solves nine deterministic cases with exact fractions before rounding each affine backup. It also checks the state permutation connecting `storage` and `shuffled`. For the general loop, table construction visits slots in increasing order and restriction sorts and deduplicates them. The scan scores every legal action with the existing finite checks. Strict comparison keeps the first maximum and the sign of its zero. The [standalone tests](../../../mdp/tests/table.rs) cover unsorted proposals, terminal states, signed zeros, and a losing action that overflows. No sampling rule or search budget changed.

## Review the Records

Fetch this group once from the repository root. Run the [reader](report.py) offline. The reader rebuilds the case order, checks every timing group and compares the two complete Markdown tables. It uses 20,000 draws from `random.Random(45701).choices` with 16 entries per draw. The endpoints are the 500th and 19,500th sorted values. Run `python3 -BS crates/bench/compare/partition/test_report.py` for synthetic checks without data.

```sh
python3 -EsB scripts/data fetch --group partition
python3 -BS scripts/measurements.py run --group partition -- \
    python3 -BS crates/bench/compare/partition/report.py bench/measurements/records/partition --check
```

## Repeat the Study

The [recipe](repeat.sh) requires Linux, Bash, Python, Rust, and the [test inputs](../../measurements/README.md#test-data). It writes the working directory to standard output. Keep it for diagnosis. Use the same Rust release as the original run to compare builds. New timings will vary.

```sh
python3 -EsB scripts/data fetch --package tests
python3 -EsB scripts/data fetch --group partition
bash crates/bench/compare/partition/repeat.sh
```

The [inventory](../../measurements/partition.sha256) names the revised worker's source files. The records preserve 40 files that differ from the previous library and [two inputs](initial.sha256) for the initial loop. The recipe checks both [packet digests](packets.sha256) before compiling. The published search module reexports the same sampler through a named module for links from older protocols. It also adds a test of the random stream. The collector keeps the original direct import. The solver code is unchanged.

The original Arm machine lacked a native Rust compiler. The first attempt stopped before any measurements. For the cross build, append `--stage-only` to the recipe. On HW4 install the Rust target `aarch64-unknown-linux-gnu`. Use `compile --arm-linker PATH` for each packet with a linker that forwards arguments to `zig cc -target aarch64-linux-gnu.2.31` after omitting `-Wl,-O1`. We used Zig 0.17.1 and Rust 1.101.0 with no CPU tuning. Copy each compiled tools directory to HW1. The measurement command checks the program digests and target architecture. Run the following there, with the directories named `tools0` and `tools1`. We used logical CPU 2 on HW1 and CPU 3 for the native builds on HW4.

```sh
for panel in 0 1; do
    python3 -BS "tools$panel/build.py" measure --cpu 2 --panel "$panel" "panel$panel"
done
```

For a new comparison copy each host's output to `panel0/hw1`, `panel0/hw4`, `panel1/hw1`, and `panel1/hw4` under a copy of the extracted record directory. Keep its `initial` and `split` source folders. Run `report.py` in a disposable checkout with that directory and omit `--check` to write new tables.
