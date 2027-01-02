# CPU Samples and Heap Allocations on Flex

The backward pass and gradient checks accounted for 44.4% of CPU samples and 52.7% of cumulative allocated bytes at a batch size of 128. The optimizer accounted for 12.8% of samples at that size and about a quarter at batches of 1 and 17. These profiles describe one Rust executable. Use the [separate paired runs](../../flex/columns/README.md) to compare latency and throughput.

The executable was `joint471`, a release build with `cpu-fast,search`. The [worker](../../../../../../burn/bench/supervised.rs) trained a shared classification and regression network with grouped updates, seed 41, and a learning rate of 0.004. The three shapes use 1, 17, and 128 rows respectively. The single-threaded processes ran on logical CPU 8 of [HW4](../../../../../measurements/hardware.md) with a nice value of 14.

## CPU Samples

Each of 96 new processes per shape ran two warmup fits of 129 updates. A third fit reset the model and Adam state, completed one initial update, and profiled updates 2 through 129 together. The [profile range](../../../../../../burn/bench/q_control/timing.rs) includes reading the losses and waiting for the final state. Setup, the first update, and serialization fall outside it. An earlier trial of the smallest shape used shorter warmup fits. Its ten samples are excluded.

The table counts samples by the full call stack. Percentages use the sample count for the shape. Per Process gives the minimum / median / maximum number of samples per process.

| Shape | Samples | Per Process | Forward | Backward | Optimizer | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 999 | 8 / 10 / 18 | 340 (34.0%) | 365 (36.5%) | 260 (26.0%) | 34 (3.4%) |
| odd | 1,155 | 10 / 12 / 19 | 416 (36.0%) | 416 (36.0%) | 296 (25.6%) | 27 (2.3%) |
| wide | 2,850 | 27 / 29 / 36 | 1,201 (42.1%) | 1,265 (44.4%) | 364 (12.8%) | 20 (0.7%) |

* Forward includes the network, graph construction, and both losses under [`Heads::loss`](../../../../../../burn/src/supervised/heads.rs).
* Backward includes differentiation and gradient checks under [`Losses::backward`](../../../../../../burn/src/_adam/check.rs).
* Optimizer covers `ModuleOptimizer::step` and its callees.
* Other covers any stack without these frames, including incomplete stacks.

The requested frequency was 2,000 Hz. The recorded 500 microsecond period describes that request. System timer resolution and signal delivery limit the actual interrupt rate. The counts weight each stack by the number of samples recorded for it. They cannot partition elapsed time or establish a speedup. All processes repeated the same fixture, and periodic sampling can favor particular parts of an update.

## Heap Snapshots

A separate process per shape used `libtcmalloc`, ran two warmup fits of 33 updates, and profiled updates 2 through 33 of a fresh fit. The [heap sampler](../../../../../../burn/bench/q_control/host.rs) took one snapshot before the group and one after it. Each cell gives objects / bytes. The four phase columns and Total use differences in cumulative allocations. Live Change uses differences in allocations still live at the two snapshots.

| Shape | Forward | Backward | Optimizer | Other | Total | Live Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 5,568 / 467,328 | 4,224 / 288,384 | 2,892 / 560,884 | 283 / 63,368 | 12,967 / 1,379,964 | 99 / 14,404 |
| odd | 6,016 / 756,480 | 4,416 / 673,216 | 2,892 / 565,492 | 283 / 63,368 | 13,607 / 2,058,556 | 99 / 19,012 |
| wide | 5,952 / 5,269,408 | 4,384 / 6,646,816 | 2,892 / 622,528 | 283 / 63,368 | 13,511 / 12,602,120 | 99 / 76,048 |

All initial counters were zero. For the wide batch the group allocated 12,602,120 bytes cumulatively and had 76,048 additional live bytes at the second snapshot. These counters cover allocations visible to the profiling allocator. Neither measures peak memory, resident pages, or leaks. The CPU and heap profiles used separate processes, allocators, and group lengths.

## Prediction Storage

The [prediction test](../../../../../../burn/bench/supervised/outputs.rs) runs both interfaces on one frozen CPU model with 32 features, 128 hidden units, and eight outputs. Each input is a prefix of the same 512 rows. All outputs matched exactly. `predict_batch` returns a dense buffer whose rows the caller borrows. `predict` returns individually owned rows. Both paths share the forward pass.

| Rows | Dense | Owned | Dense Live | Owned Live |
| --- | --- | ---: | ---: | ---: |
| 1 | 27 / 1,680 | 29 / 1,736 | 1 / 32 | 2 / 56 |
| 17 | 29 / 21,672 | 47 / 22,624 | 1 / 544 | 18 / 952 |
| 128 | 29 / 160,185 | 158 / 167,353 | 1 / 4,096 | 129 / 7,168 |
| 512 | 29 / 639,417 | 542 / 668,089 | 1 / 16,384 | 513 / 28,672 |

Each entry gives objects / bytes in one warmed call to the release build. Dense and Owned count cumulative allocations. Live counts outstanding allocations since profiling began, with only the current result retained. At 512 rows the dense result avoided 513 allocations and reduced live storage by 12,288 bytes. The individually owned result needs both the initial dense buffer and a copy of its values during conversion. Under this 64-bit allocator the extra cumulative cost was 56 bytes per row, including 32 bytes of data and 24 bytes for the inner vector. This experiment measures neither peak memory nor latency.

Each process ran both paths before profiling. The sampler then took a baseline and one snapshot after each call, with the dense path first and last for each size. The test drops the preceding result between samples. All three processes gave identical [counter headers](../../../../../measurements/index.md#supervised-profiling) with SHA-256 `3d64771104350580824a4830f08196c7065e8312cf78e2801d924409d598db01`. The executable had SHA-256 `13cd68085ebb12cfc46f3a582b15f3382769cfbc72def42e407acef884a1d4b2`. Stack frames and addresses remain private.

To repeat this check on Linux, choose an available logical CPU for `cpu` and run the following commands from the repository root with Bash, `jq`, and `libtcmalloc`. Compare the headers on the same toolchain and backend. On a different system, check the row counts and the storage tradeoff before comparing byte totals.

```bash
set -euo pipefail
cpu=8
out=$(mktemp -d)
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
worker=$(cargo test --locked --manifest-path crates/burn/Cargo.toml --release --no-run \
    --no-default-features --features cpu-fast,search,mlp-plan --example supervised \
    --message-format=json | jq -r 'select(.executable and .target.name=="supervised")|.executable')
for n in 1 2 3
do
    taskset -c "$cpu" nice -n 14 env LD_PRELOAD=libtcmalloc.so.4 \
        MCTS_BENCH_PROFILE="$out/predict$n" MCTS_BENCH_HEAP_BLOCK=1 \
        HEAP_PROFILE_ALLOCATION_INTERVAL=0 HEAP_PROFILE_INUSE_INTERVAL=0 \
        HEAP_PROFILE_TIME_INTERVAL=0 \
        "$worker" --exact outputs::prediction_storage --test-threads=1
    awk 'FNR==1' "$out/predict$n."*.heap > "$out/headers$n"
    cmp "$out/headers$n" crates/bench/compare/training/supervised/profiling/host/outputs.txt
done
```

## Verify Offline

Run the [reader](review.py) with the Python standard library from the repository root.

```sh
folder=crates/bench/compare/training/supervised/profiling/host
python3 -BS "$folder/review.py"
```

The [anonymous summary](../../../../../measurements/index.md#supervised-profiling) has SHA-256 `99b3926b7f8050dea160d679b63a98186487123ed329620f46c90c72806d4488`. Its first line gives field order, the executable hash, and a digest of the private inputs. Each remaining line stores 96 vectors of CPU counts in process order and two heap snapshots with headers and counts by phase. The reader checks the executable hash against the paired comparison, validates each vector, reconciles the heap headers, and regenerates both tables.

Only the original files support independent frame attribution. To repeat that step, set `worker` to the original executable and `cpu` and `heap` to the respective private capture directories. Keep the original file name of the executable. The [collector](collect.py) needs GNU `nm` and the worker's symbols.

```sh
python3 -BS "$folder/collect.py" "${worker:?}" "${cpu:?}" "${heap:?}" | cmp - "$folder/counts.jsonl"
```

The collector locates the three functions by symbol range and relocates them using each profile's mapping of the executable. It uses the interrupted instruction directly and moves return addresses back one byte to identify their callers. A stack with two different phase markers fails validation. The [heap parser](../../../control_profile_trace.py) supplies the live and cumulative fields.

For each shape the source digest covers the CPU request and reply files, the heap request and reply files, 96 CPU profiles in numeric order, and both heap snapshots. Each file contributes its length as eight little-endian bytes followed by its contents. The capture retained one CPU reply file per shape. The collector verifies those replies and the heap replies against their requests and checks the matching fixtures, repeated losses, and shared 33-update prefixes. It cannot verify a separate loss trace for every sampled process.

## Repeat the Capture

Use the [release build](../../flex/README.md#repeat-the-comparison) with Linux `gperftools`, and set `worker` to the supervised executable. Raw profiles contain process mappings and local paths. Keep them in a private directory outside the repository. These commands preserve the same input and file layout. A fresh run will have different samples and source hashes.

```sh
set -eu
worker=${worker:?}
umask 077
private=$(mktemp -d)
cpu="$private/cpu"
heap="$private/heap"
mkdir "$cpu" "$heap"
unset CPUPROFILE CPUPROFILESIGNAL HEAPPROFILE HEAPPROFILESIGNAL
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

profile_flex_shape() {
    label=$1
    spec=$(printf '{"objective":"joint","shape":%s,"seed":41,"rate":0.004,"group":true}' "$2")
    printf '%s\n' "$spec" '[129,2,false]' '[129,1,false,true]' > "$cpu/$label.in"
    printf '%s\n' "$spec" '[33,2,false]' '[33,1,false,true]' > "$heap/$label.in"
    for index in $(seq 1 96)
    do
        taskset -c 8 nice -n 14 env LD_PRELOAD=libprofiler.so.0 \
            CPUPROFILE_FREQUENCY=2000 MCTS_BENCH_HEAP_BLOCK=0 \
            MCTS_BENCH_PROFILE="$cpu/$label-$index.prof" \
            "$worker" < "$cpu/$label.in" > "$cpu/$label.out"
    done
    taskset -c 8 nice -n 14 env LD_PRELOAD=libtcmalloc.so.4 \
        MCTS_BENCH_PROFILE="$heap/$label" MCTS_BENCH_HEAP_BLOCK=1 \
        HEAP_PROFILE_ALLOCATION_INTERVAL=0 HEAP_PROFILE_INUSE_INTERVAL=0 \
        HEAP_PROFILE_TIME_INTERVAL=0 \
        "$worker" < "$heap/$label.in" > "$heap/$label.out"
}

profile_flex_shape tiny '[1,12,7,3]'
profile_flex_shape odd '[17,12,31,3]'
profile_flex_shape wide '[128,32,128,8]'
folder=crates/bench/compare/training/supervised/profiling/host
python3 -BS "$folder/collect.py" "$worker" "$cpu" "$heap" > "$private/counts.jsonl"
python3 -BS "$folder/review.py" "$private/counts.jsonl"
```
