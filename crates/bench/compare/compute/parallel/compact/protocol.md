# CPU Acceptance Screen for Sparse Menus

Compare the original CPU planner A with B from the [shared patch](../../../../measurements/menus.patch). B keeps the caller's exclusions when a full block might exceed the index limit. Otherwise a validated observation containing all legal actions can use the table mask. The question is whether the complete revision still helps sparse requests and meets the original safety limits for genuine restrictions.

## Scope

Use the eight [public panels](../../../../measurements/samples.md) (`../menus/reveals.json`) of the [menu screen](../menus/protocol.md). Repeat every input, budget, process order, and timing block. These known inputs give a regression check. The previous run used a different binary and timing window. Differences between two screens can reflect layout or machine conditions. They cannot isolate the cost of the extra bound or establish a benefit on another architecture.

The guard allows all measured shapes. The largest block in its calculation has 32 rows, at most 33 nodes per row and at most 41 fields per node for two players and 32 slots. The product is 43,296. Even the largest case is far below the signed index limit. Check the [original logical counts](../../../../measurements/samples.md) (`../menus/work.tsv`) byte for byte, together with all [decision, menu, and stream fingerprints](../../../../measurements/samples.md) (`../menus/checks.tsv`). The counts exclude the new size calculation. The clock includes it. Oversized layouts require separate correctness tests.

## Locked Decision

Apply the [original reader](../menus/results.py) to 17 cases at two and 32 visits each. A process compares both libraries in the same client. Reverse the link order in the other process for each panel. Both workers run their fixed checks first. Keep every clock and use the same within-process controls and first-call products. Require exact agreement on all report fields, sampled actions and final streams as in the original protocol.

- All 34 cases must pass the original control, warm safety and first-call tests. Each control median must be within 5% of one, with six panels within [0.80, 1.25]. Both warm B/A medians must be at most 1.05, six panels at most 1.15 in both orders and the median paired first-call product at most 1.44.
- For a gain, require fewer exclusion vectors, both medians at most 0.90, seven panels below one in both orders and six at most 0.95 in both orders. Retain the original slowdown flag when controls pass, both medians exceed 1.05 and six panels lose in both orders.
- Preserve the original `advance` verdict. Add the stronger [confirmation requirement](../portable/protocol.md). Set `accept` only if `advance` and `distinct_low` both hold. This requires gains on two repeated states (`sr`) at both budgets and on 64 distinct states (`su`) at two visits.
- Report the eight sparse subset cases (`z1`, `zu`, `zr`, `qu` at both budgets) separately from the dense restriction `du`, the mixed batch `mr` and unrestricted sparse inputs. Inspect both order medians and every failed gate, even when another case qualifies. The screen carries no confidence claim.

## Reproduction

Use the original source snapshot listed by [the menu inventory](../menus/source.sha256). The [registration](source.sha256) binds that inventory, the shared patch, both [binary identities](../../../../measurements/samples.md) (`binaries.json`), the protocol, and the [driver](study.py). The registered run reuses the original core and control libraries. B uses the same optimized Rust flags and path mappings as the [menu builder](../menus/build.py), with warnings denied. In `ab`, A is left. In `ba`, A is right. Both use one logical CPU on Linux at nice level 15. An exclusive start file prevents a second registered attempt. Retain incomplete runs privately and never select runs by elapsed time.

Given an extracted record directory, verify every digest and reconstruct the three tables with Python 3.11 or newer. No Rust build is needed for this check.

```sh
d=crates/bench/compare/compute/parallel/compact
python3 -BS "$d/study.py" --records "$records"
```

For a new timing window, use a new private directory and one available CPU. The builder applies the patch only in a private copy. The client and the input and comparison rules stay fixed. A fresh build may produce different binary digests. The reader still requires the same fingerprints and logical counts.

```sh
tmp=$(mktemp -d)
python3 -BS "$d/study.py" build --work "$tmp/build"
python3 -BS "$d/study.py" check --work "$tmp/build"
taskset -c "$cpu" nice -n 15 python3 -BS "$d/study.py" repeat \
  --work "$tmp/build" --records "$tmp/records" --out "$tmp/tables"
```

The registered command uses `run` in place of `repeat` and the frozen binaries. Only the three summary tables and record digests belong in the study directory. Keep the full clocks and process reports outside Git.
