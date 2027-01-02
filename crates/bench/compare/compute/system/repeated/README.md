# Repeated CPU Inputs

**Keep the ordinary forward pass.** Both ways to index features on each new batch slowed all three distinct-row controls beyond the 5% limit. Indexing once for 48 uses of the same matrix passed all three checks. This benefit requires repeated inputs across calls.

| Synthetic Shape | Ordinary Pair | Index Twice | Share per Pair | Keep for 48 Pairs | Distinct, Twice | Distinct, Shared | Distinct, Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff | 75.58 | 1.170 | 1.733 | 3.168 | 0.752 | 0.876 | 1.026 |
| Lake | 19.55 | 1.425 | 1.689 | 2.031 | 0.839 | 0.897 | 0.995 |
| Inventory | 27.89 | 1.742 | 2.122 | 2.705 | 0.858 | 0.919 | 0.981 |

The time in microseconds is the median for two ordinary successor calls on a matrix with repeated rows. The other columns give the paired median of ordinary time A divided by candidate time on each input. Larger is faster. The [timing plan](timing.md) specifies the two ordinary controls, order checks, and thresholds. The [summary](../../../../measurements/samples.md) (`summary.tsv`) includes all controls and exclusions. Its last column estimates the fraction of a full update that these calls would have to consume for a 1.05× overall speedup if every other cost stayed fixed. Values above one rule that out under the assumption.

## Scope

The [numerical check](protocol.md) compared 211,578 score slots, 30,954 greedy decisions, and 1,704 public target values across the applicable cases. It found no bit differences. The first attempt stopped in a two-column rejection fixture. Guarding its third-column assignment let that fixture reach the intended width check. A separately rounded product can still reverse a strict choice in the [witness](fixed.rs). Both tested row counts on this host took the fused result.

The kept input and row map use 8,280, 976, and 1,116 bytes of logical data. Peak allocation also includes spare capacity, the temporary hash table, and restored outputs. The map belongs to the input. Predictions must change with the model. This experiment kept the two models fixed. It measured neither gradients nor optimizer steps. Consequently it gives no evidence about complete training speed, rollback, or return.

[Prepared batches](../../../../../burn/src/dqn/_prepared.rs) can retain inputs, but permit custom networks whose predictions can depend on other rows. The [ordinary benchmark](../../../../../burn/bench/q_control.rs) prepares one batch per chunk and reuses a whole replay when repeating the benchmark. A single fit typically reads each batch once. The [averaging example](../../../../../burn/examples/average.rs) reuses one batch, with only two input columns and a single live successor. Both fall outside this numerical check.

## Provenance

The timing child used 1.297 CPU seconds in 1.349 elapsed seconds on one logical CPU of [HW4](../../../../measurements/hardware.md). The child high-water mark was 13,556 KiB. The process snapshots saw no selected compiler at either endpoint. Other host activity could still affect this short run. All 14 paired blocks per shape come from one process.

[Locks](../../../../measurements/samples.md) (`lock.tsv`) distinguish measured inputs from the portable files. The local locks have no independent timestamp. The original build used Rust 1.101.0, the [listed project sources](rust.sha256), and existing release libraries. It compiled the project libraries directly with `rustc` using `rl` and `learning` for the root and `cpu` and `cpu-fast` for Burn. Search was disabled. The portable build uses Cargo to resolve the release libraries. The checker undoes editorial changes to verify the original protocols, mechanical probe, and generated timing source. Formatting preserved the Python analysis syntax tree. The portable clock takes an explicit output directory.

## Checks

Ordinary tests need only Python 3.11 or later. For the original results, restore the three archived records separately and compare every summary row.

```sh
s=crates/bench/compare/compute/system/repeated
python3 -BS "$s/test_review.py"
python3 -BS "$s/review.py" --records "$s/records" | diff -u "$s/summary.tsv" -
```

A fresh measurement uses no archived records. Use Linux x86-64 with FMA, a populated offline Cargo cache, and CPU 7 available. Run the numerical check first. New timings will differ.

```sh
set -eu
s=crates/bench/compare/compute/system/repeated
mkdir -p archives/lab
w=$(mktemp -d archives/lab/repeated.XXXXXXXX)
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=1
cargo build --manifest-path crates/burn/Cargo.toml --lib --release \
    --offline --locked --no-default-features --features cpu-fast \
    --message-format=json-render-diagnostics > "$w/messages.jsonl"
python3 -BS "$s/reproduce.py" "$w/messages.jsonl" "$w/probes"
"$w/probes/fixed" > "$w/probes/fixed.log"
taskset -c 7 nice -n 15 python3 -BS "$s/run_clock.py" "$w/probes"
python3 -BS "$s/analysis.py" "$w/probes/timing.tsv" > "$w/summary.tsv"
```
