# CPU Plan Heap Allocations

At batch size 128, cumulative allocation fell from 12,602,120 to 735,712 bytes for 32 updates. The [CPU plan](../../../archive/plan/README.md) retained one new allocation of 32 bytes at the end of each capture. The plan creates its Adam state and grows its workspace before the first snapshot. Those buffers fall outside these counts.

The [ordinary Flex worker](../../../archive/joint/README.md) used `joint471`. The plan used `fit485` with `mlp-plan` enabled and `--cpu-plan` selected. They are different release binaries. Both used the same [heap capture procedure](../README.md#heap-snapshots) with dynamically preloaded `libtcmalloc.so.4`. The figures cover allocations visible to that allocator. They cannot measure peak memory, total working storage, or speed.

## Allocation and Loss Checks

Each of the six processes ran two warmup fits of 33 updates. A fresh fit completed one initial update before profiling updates 2 through 33 as a group. Every pair used the same requests, initial weights, training data, and evaluation rows with seed 41. Batches contained 1, 17, or 128 rows. Each example trained both classification and regression outputs.

The memory columns give objects / bytes. Flex and Plan show cumulative allocations between the two snapshots. The Live columns show the net change in live allocations. Changed Losses counts unequal recorded values among the 33 losses, including the initial update. Maximum Gap gives the largest absolute difference.

| Shape | Flex | Plan | Flex Live | Plan Live | Changed Losses | Maximum Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 12,967 / 1,379,964 | 194 / 13,984 | 99 / 14,404 | 1 / 32 | 0 | 0 |
| odd | 13,607 / 2,058,556 | 514 / 284,512 | 99 / 19,012 | 1 / 32 | 15 | 2.38419e-07 |
| wide | 13,511 / 12,602,120 | 418 / 735,712 | 99 / 76,048 | 1 / 32 | 27 | 7.15256e-07 |

Every loss difference passed the f32 limit `5e-6 + 5e-5 × abs(Flex loss)`. Both warmup traces also matched the profiled trace within each worker. The heap runs exported no final weights or predictions. The loss comparison cannot establish bitwise equality of training state.

## Remaining Plan Allocations

The first four columns after Shape partition allocations by stack frame. Tensor Access covers [`plan::packed`](../../../../../../../burn/bench/supervised/plan.rs), which obtains Flex tensors for inputs and targets. GEMM covers [matrix products](../../../../../../../burn/src/_matrix.rs) under `gemm_basic`. Adam covers [`State::advance`](../../../../../../../burn/src/_matrix/fit.rs). Other includes the sole surviving allocation in each capture.

| Shape | Tensor Access | GEMM | Adam | Other | Buffer Tally |
| --- | --- | ---: | ---: | ---: | ---: |
| tiny | 192 / 13,824 | 0 / 0 | 0 / 0 | 2 / 160 | 0 / 0 |
| odd | 192 / 13,824 | 320 / 270,528 | 0 / 0 | 2 / 160 | 160 / 233,472 |
| wide | 192 / 13,824 | 224 / 721,728 | 0 / 0 | 2 / 160 | 64 / 720,896 |

Buffer Tally separately counts stacks containing `dyn_stack::mem::MemBuffer::new`. It overlaps GEMM. The stacks identify temporary buffers but cannot distinguish packing from other uses. No allocation stack contained the Adam marker. The worker still updated both moments and weights.

## Verify Offline

The [reader](review.py) uses the Python standard library. It checks the [plan counts](../../../../../../measurements/index.md#supervised-profiling) against the [original heap counts](../../../../../../measurements/index.md#supervised-profiling) and retrieves both workers' Rust loss traces from the separate paired archives. Each worker hash and each pair of 33-loss traces must match the corresponding heap capture by SHA-256. The plan summary digest is `d6f73f7412ac08c3a4ffac3c9e9403bfbcae370bf44156d9788083c0400949e1`.

```sh
folder=crates/bench/compare/training/supervised/profiling/host/plan
python3 -BS "$folder/review.py"
```

To verify the private inputs and stack attribution, supply the ordinary executable and its capture directory followed by the plan executable and its directory. The [collector](../collect.py) uses GNU `nm` and the original executable names. Each directory contains the three sets of `.in`, `.out`, `.0001.heap`, and `.0002.heap` files. The reader checks the input digest, both snapshots, and the saved worker replies. Keep these files outside the repository.

```sh
python3 -BS "$folder/review.py" --raw "$flex" "$original" "$plan" "$planned"
```
