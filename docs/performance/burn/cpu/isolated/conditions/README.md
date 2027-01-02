# CPU Placement and Training Tails

Running a second Rust trainer on the same physical core raised both P50 and P95 in all 36 matched repetitions on this Linux x86-64 host. Running it on another core had much less effect. A separate Rust/JAX comparison still had three unresolved training metrics.

## Placement Probe

The [Rust-only probe](../../../../../../crates/bench/measurements/index.md#burn-cpu-isolated) used the [same schedule and replay](../README.md#what-the-timing-covers) with batch 96, hidden width 128, 16 updates, and target sync every eight steps. Each repetition warmed three fresh workers for 24 fits each. The primary on CPU 2 then timed 41 fits per condition in shuffled order. `idle` added no competing work. `other` ran a rival on CPU 5 and `sibling` ran it on CPU 10, a verified SMT sibling of CPU 2.

Each row summarizes 12 repetitions. Times are medians of block medians in milliseconds. Ratio cells show P50 / P95, dividing within each repetition before taking medians. Block P95 is the 39th of 41 sorted fits.

| Workload | Idle in Milliseconds | Other in Milliseconds | Sibling in Milliseconds | Other / Idle | Sibling / Idle | Sibling / Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff DQN | 1.9163 | 1.9662 | 3.4998 | 1.0235 / 1.0160 | 1.8221 / 1.8049 | 1.7880 / 1.7725 |
| Cliff Double DQN | 2.5671 | 2.5582 | 4.6825 | 0.9907 / 0.9896 | 1.8195 / 1.8120 | 1.8294 / 1.8162 |
| Lake Double DQN | 1.3231 | 1.3204 | 2.3436 | 0.9961 / 0.9973 | 1.7761 / 1.7584 | 1.7864 / 1.7575 |

The [driver](../../../../../../crates/bench/compare/cpu/isolated/interference.py) requested 200 rival fits before timing, checked that the reply was still pending afterwards and verified identical final values and losses. Overlap duration is unknown. The order was randomized without enforcing balance. All sibling ticks were busy in the 36 `sibling` blocks, and seven of the other 72 blocks also recorded some sibling activity. The counters include unrelated work.

## Independent Process Pairs

[Timings](../../../../../../crates/bench/measurements/samples.md) (`timings.csv`) compare fresh workers sequentially on CPU 2, with balanced starting order, 41 fits and 1,601 resident predictions each. JAX 0.12.1 used inline CPU dispatch. Each workload had 16 pairs against a fully unrolled scan (`full`) or a static fit (`static`). Per-workload maxima of [peak RSS](../../../../../../crates/bench/measurements/samples.md) (`memory.csv`), including runtime, spanned 8.22 to 8.97 MiB for Rust and 651 to 799 MiB for JAX.

The [5% margin check](../../../../regression/pairs.md) passed all 12 inference metrics and nine of 12 training metrics. [Evidence](../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) includes 95% simultaneous intervals within each report. The three unresolved Rust/JAX ratios follow.

| Fit | Metric | Paired | Interval | Pooled |
| --- | --- | ---: | ---: | ---: |
| Full Cliff Double DQN | P95 | 0.8003 | 0.7268--0.9269 | 0.8294 |
| Static Lake Double DQN | P50 | 0.5959 | 0.5413--1.9112 | 0.5891 |
| Static Lake Double DQN | P95 | 0.5964 | 0.5224--1.9293 | 1.0730 |

All pairs remain in the results. Omitting pair 5 alone would raise the full Cliff Double DQN pooled P95 ratio to 2.1155. Rust blocks 5 and 6 each showed about 0.8 GHz at both endpoints and zero busy sibling ticks. On static Lake Double DQN, all 33 observations at or above each pooled P95 came from one block per side (Rust 12 and JAX 7). Omitting pair 12 gives 0.6745 and omitting pair 7 gives 2.5556. [Endpoint samples](../../../../../../crates/bench/measurements/index.md#burn-cpu-isolated) cannot identify a process or reconstruct clock speed throughout a block.

Twelve Cliff DQN A/A pairs using the same Rust binary gave training P50 / P95 ratios of 1.0011 / 0.9950 and inference ratios of 1.0008 / 0.9947. These controls are excluded from the margin count. The inference P95 interval of 0.5697 to 1.1826 remains too wide to establish equivalence.

Full Cliff **DQN** now had a pooled P95 ratio of 0.7696 versus the [earlier 1.198](../README.md#compilation-boundaries). The recorded Rust and replay hash prefixes match. The JAX worker fingerprint, pair count, and order seed changed. These experiments leave the cause of that earlier slowdown open.

The [candidate repeat](candidate/README.md) revisits both unresolved workloads and checks each with a same-binary control.

## Reproduction

Run `python3 -BS docs/performance/burn/cpu/isolated/conditions/check.py` to recompute the placement contrasts and verify all 28 paired ratios offline. Pooled quantiles, tail membership and pair deletion require the original per-call JSON.

For a fresh run, follow the [parent setup](../README.md#reproduction) through the `host_panel` function definition. Adapt all CPU assignments to local topology and run sequentially. Regenerate `broad.json` with the exact binary used for the probe.

```bash
host_panel broad 16 96 128 8 27557 726217 10
dest="$out/conditions"
mkdir "$dest"
python3 -BS crates/bench/compare/cpu/isolated/interference.py "$bin" "$out/broad.json" \
    "$dest/probe.csv" cliff-dqn-27557 cliff-double-27557 lake-double-27557 \
    --cpus 2 10 5 --repeats 12 --order-seed 238654
compare_host() {
    local name=$1 blocks=$2 rc=0
    shift 2
    taskset -c 2 python3 -B "$bench/control.py" "$bin" --engine schedule \
        --seed 27557 --workers 1 --steps 16 --batch 96 --hidden 128 --sync 8 \
        --first-operation train --isolate-workers --warmup 11 --warmup-ms 75 \
        --repeat 41 --infer-repeat 1601 --order-seed 9821 --blocks "$blocks" \
        --diagnostics --gate --check-trace --json "$dest/$name.json" "$@" || rc=$?
    printf '%s %s\n' "$name" "$rc"
    test "$rc" -le 1 && test -s "$dest/$name.json"
}
compare_host full 16 --task cliff --method double dqn --jax-cpu-dispatch inline --jax-unroll 0
compare_host static 16 --task lake cliff --method double dqn --jax-cpu-dispatch inline --jax-static
compare_host aa 12 --task cliff --method dqn --reference "$bin"
export_host() {
    python3 -BS "$bench/control_table.py" --phase host-repeat "$@" "$dest"/{full,static,aa}.json
}
export_host > "$dest/timings.csv"
export_host --memory > "$dest/memory.csv"
export_host --cpu-conditions > "$dest/cores.csv"
python3 -BS "$bench/control_evidence.py" --margin 0.05 "$dest"/{full,static}.json \
    --aa "$dest/aa.json" > "$dest/evidence.csv"
```
