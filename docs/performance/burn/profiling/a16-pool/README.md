# Guarded Pages on the A16

**Keep the original allocator in production.** The experimental spill policy reduced reserved capacity and device memory consumption by 12 MiB after repeated calls in all nine two-graph cases. Half of that saving survived explicit cleanup with the graphs still alive. In a separate CPU test the same policy rejected the 33rd extra 64 KiB slice during recording. With permission to grow it then reserved 2 MiB more than the original allocator.

## What the Guard Probe Saw

The [probe](../../../../../crates/bench/compare/cubecl/pool/guard-probe.patch) counts metadata pages held by at least one live graph guard. Multiple guards on one page count once. It leaves the allocator policy intact. Each of the 11 probe processes produced the same JSON bytes as its `score` peer without the probe. Its 176 diagnostic records matched the [stage data](../../../../../crates/bench/measurements/index.md#burn-a16-pool) on page size, page count, live bytes, padding, and allocation count. Counts below describe the original 8 MiB metadata pool. The other builds ran without the probe.

* After recording training, exactly one page was guarded. Both rolling cases already held a second unguarded page. Adding the inference graph brought all nine two-graph cases to two guarded pages. The first training request added a third page. Through repeated calls, two stayed guarded.
* Explicit cleanup released the third page while both graphs remained alive. Dropping inference and then training reduced the guard count to one and then zero. The final cleanup released all reserved pool memory. The third page held temporary work even with in-place scoring.
* Resident inference used two pages with one guard. Ordinary Burn training and resident inference used a single unguarded page. The [candidate](../../../../../crates/bench/compare/cubecl/pool/guard-spill.patch) saved 6 MiB and zero respectively.

A recorded graph can address an allocation after its temporary handle expires. CubeCL skips every guarded page when finding space. The candidate still excludes these pages. It searches existing primary and spill pages before growing. A single guarded primary and no writable spill page allow a 2 MiB secondary page. An unguarded page that cannot fit the request, or a second ordinary page, keeps normal 8 MiB growth. The [fixed control](../../../../../crates/bench/compare/cubecl/pool/control-2m.patch) changes all small pages to 2 MiB, even without graphs.

## Memory Evidence

All values are MiB in the order **old scoring / in-place scoring / fixed / spill**. Both allocator variants use in-place scoring. Each of the 55 fresh processes ran one specification. `repeated` follows four fits and four predictions. `retained` follows weight verification and explicit cleanup with the model and recordings still alive. Reserved bytes count CubeCL device pools. Device delta is the decrease in CUDA device-wide free memory since context setup. These overlapping measurements miss transient peaks. The [memory export](../../../../../crates/bench/measurements/samples.md) (`memory.csv`) includes exact counts and digests.

| Workload | Repeated Reserved | Repeated Device Delta | Retained Reserved | Retained Device Delta |
|---|---:|---:|---:|---:|
| Lake, Inventory, Cliff | 30 / 30 / 12 / 18 | 48 / 48 / 30 / 36 | 22 / 22 / 10 / 16 | 40 / 40 / 28 / 34 |
| Tiny, rolling | 30 / 30 / 12 / 18 | 42 / 42 / 24 / 30 | 22 / 22 / 10 / 16 | 34 / 34 / 22 / 28 |
| Irregular | 30 / 30 / 12 / 18 | 50 / 50 / 32 / 38 | 22 / 22 / 10 / 16 | 40 / 40 / 28 / 34 |
| Resident | 22 / 22 / 10 / 16 | 40 / 40 / 28 / 34 | 22 / 22 / 10 / 16 | 40 / 40 / 28 / 34 |
| Eager | 8 / 8 / 2 / 8 | 20 / 20 / 14 / 20 | 8 / 8 / 2 / 8 | 20 / 20 / 14 / 20 |
| Wide | 52 / 46 / 28 / 34 | 64 / 58 / 40 / 46 | 38 / 38 / 26 / 32 | 50 / 50 / 38 / 44 |
| Groups | 44 / 38 / 22 / 26 | 56 / 50 / 34 / 38 | 30 / 30 / 20 / 24 | 42 / 42 / 32 / 36 |
| Straddle | 36 / 36 / 18 / 24 | 52 / 52 / 34 / 40 | 28 / 28 / 16 / 22 | 40 / 40 / 28 / 34 |

The [previous worker](../a16-workspace/README.md) exported weights and rebuilt the network for scoring after a fit. The new worker scores the trained model directly. Only Wide and Groups changed memory readings between the two scoring builds. Each held one fewer 6 MiB adaptive page from the first fit until explicit cleanup. Account for this separately when evaluating the allocator. The two historical builds also differ in other source files. The current-scoring worker in the capture had SHA-256 `d35d02c8be0cb2a4f7ceb179cd076a059e09355c968339463a662aed23d33bda` for `crates/burn/bench/q_control.rs`.

Live bytes at `repeated` were unchanged across all five arms per workload. Online and target weights matched exactly. Groups used 3,715,744 live metadata bytes before capture, requiring two fixed pages. It held four fixed pages after repeated calls and three after cleanup. The exporter identifies metadata pools by the 64 KiB slice limit because the larger allocation arena also reports sliced 2 MiB pages.

## CPU Counterexample

The [common tests](../../../../../crates/bench/compare/cubecl/pool/guard-semantics.patch) use real CubeCL guards, the stream capture state machine, and byte storage. One guarded 64 KiB slice remains live. The table counts **additional** 64 KiB slices. `Forbidden` permits reuse during capture. `AddOnly` allows growth on another stream. A successful test reservation is released before the second request. These are allocator semantics exercised on a CPU. The GPU panel completed every recording.

| Policy | At 32, MiB | Forbidden 33 | AddOnly 33, MiB | After Releasing the Tail and Cleaning, MiB | Library Tests |
|---|---:|---|---:|---:|---:|
| Original | 16 | Accepted | 16 | 16 | 141/141 |
| Fixed 2 MiB | 4 | Rejected | 6 | 4 | 137/141 |
| Spill | 10 | Rejected | 18 | 10 | 143/143 |

The [threshold evidence](../../../../../crates/bench/measurements/samples.md) (`cpu.csv`) includes the return to zero after release. The full 2 MiB secondary page also rejects a one-byte no-growth request. Growth then falls back to 8 MiB because the full secondary page is writable. The four fixed-control library failures used an 8 MiB metadata expectation. Changing only that test constant gave 141/141. All three arms passed the common cases for multiple guards, page renumbering, allocation failure, and the capacity boundary. Before adopting smaller pages, test how to provision enough writable space before recording, including fragmented and multi-stream demand. Growing on a forbidden path or reusing a guarded page would violate the recording contract.

## Scope and Reproduction

The [panel](../../../../../crates/bench/compare/cubecl/pool/pool.py) specifies all changes from the Lake Double DQN default of 35 steps, batch 17, width 31, target period 8, and seed 41. Tiny is one DQN step at batch 1 and width 33. Irregular uses 32 steps at 128 by 127. Wide and Groups use Cliff at 257 by 383 and 193 by 257. Straddle uses Inventory at 497 by 511. The two rolling cases carry state through groups of seven and read losses at the end.

The original A16 snapshot run used driver 580.178.04 and the default NVRTC 13.5.79 installation. The separate compiler compatibility experiment used a different library path. These Q graph and rolling paths do not invoke the project's custom NVRTC kernels. The run preceded the CUBIN loader change. The 11 Q example tests passed. The broader library run logged 290 passes, 32 failures, and 17 ignored tests. The separate compatibility run logged 320 passes, 2 failures, and 17 ignored tests. These are historical outcomes for those builds. The barriers in memory sampling preclude timing conclusions. See the [separate paired comparisons](timing.md) for the same two Rust executables without the probe.

Run from the repository root. The first command checks the upstream archive, source variants, and local dependency replacement in temporary directories. It needs GNU patch, tar, Python 3.11 or newer, and the cached `cubecl-server-0.11.4.crate` or an explicit `--crate PATH`. The next commands explicitly run the CPU tests and the GPU build and measurements. Use new output directories. The CPU panel used Rust 1.101.0 with `std,storage-bytes` and default features off. The GPU build uses the [workspace release configuration](../../../../../crates/bench/compare/cubecl/workspace/README.md) with Rust 1.100.1. The replay uses the current checkout with a shared scoring patch on the historical arm. Changes elsewhere may affect a new measurement.

```sh
study=crates/bench/compare/cubecl/pool
python3 -BS "$study/replay.py"
python3 -BS "$study/replay.py" --cpu cpu
python3 -BS "$study/replay.py" --build pool
python3 -BS "$study/replay.py" --memory pool
```

Run `python3 -BS "$study/pool.py"` without a data directory to reconcile the published guard counts and memory summaries. For an existing capture, compare the tables byte for byte with the commands below. Raw logs, binaries, and weight arrays stay outside the repository. To export a fresh run, append `--write --dest /path/to/new/tables` to each command. The program identities for memory snapshots rely on the recorded executable manifest and filenames.

```sh
python3 -BS "$study/pool.py" cpu --cpu
python3 -BS "$study/pool.py" pool
```
