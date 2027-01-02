# A Second Live Row for the Target Read

**An extra successor aligned all recorded CPU training states on Lake and a forced control.** The ordinary runs disagreed across processors in 20 of 32 Lake histories and 30 of 32 control runs. No final greedy action changed. This supports an optional reproducibility experiment. Keep the ordinary update as the default.

## What Changed

The [earlier probe](../margins/README.md) suggested that one remaining successor could explain some training differences. We froze a [new protocol](protocol.md) and tested two panels of 16 new seeds. The [worker](probe.rs) uses the public Double DQN interface with its ordinary optimizer, target copy schedule, and four original transitions. Each model trained for 64 steps. The first three tasks use the benchmark's sampled outcomes. The control always leaves one live successor.

The Guard arm counts rows with nonzero continuation in each update. If exactly one remains, it appends a copy of that transition to the **target read only**. It discards the fifth label and passes the first four labels and original four transitions to [`update_returns`](../../../../../burn/src/dqn/_returns.rs). Otherwise it calls the ordinary update. This assumes independent rows. A model that combines observations within a batch may behave differently.

The other arms use the ordinary update twice on separate learners and a Detached control that reads all four targets and feeds them back unchanged on every step. All three controls agreed on each CPU. The experiment changes no library code.

## Agreement on New Seeds

A disagreement means any loss word, update report, or recorded state differed across processors for that run. The state includes online weights, target weights, and the two Adam moments at steps 31 and 64. The copy schedule and optimizer clocks also had to match the step. Each row in the table covers 2,048 updates per arm.

| Task | Triggering Batches | Exposed Seeds | Ordinary Differences in A and B | Guard Differences | Adjusted Probability |
|---|---|---|---|---|---|
| Lake | 64 | 30 | 9 and 11 | 0 | 0.00000763 |
| Cliff | 0 | 0 | 0 and 0 | 0 | 1 |
| Inventory | 0 | 0 | 0 and 0 | 0 | 1 |
| Control | 2,048 | 32 | 15 and 15 | 0 | 0.00000000745 |

The [paired tests](../../../../measurements/samples.md) (`summary.tsv`) used the two discordant directions, with no reverse differences. We corrected for all four tasks, including the control. No exposed batch occurred on Cliff or Inventory, so the repair remains untested there. The `guard_upper` column gives an unconditional, simultaneous one-sided 95% upper confidence bound of **12.80% per task** after zero differences in 32 seeded runs. It cannot bound the probability of a difference given that Guard triggered.

### Why the Extra Row Matters

On the [first differing labels](../../../../measurements/samples.md) (`first.tsv`), 20 Lake histories and 31 control runs all had one live successor. No loss difference preceded a label difference. At the same Arm weights we appended either a terminal transition or the live transition. Both reads returned five labels. The terminal addition matched the ordinary x86-64 value in zero of these 51 cases. The live addition matched it in all 51. Over the full Arm replay the live addition changed 31 of 64 exposed Lake labels and 597 of 2,048 control labels. The terminal addition never changed one. On x86-64 neither addition changed a label. The `max_label` column covers all 64 steps, including those after the first difference. Its largest absolute difference was about 0.000000119.

The [examples](../../../../measurements/samples.md) (`examples.tsv`) show the first affected seed in each blind panel for each exposed task. A first loss step of zero means no loss difference. In the first Lake example a label changed at update 61 but all 64 loss words still agreed. The [state comparison](../../../../measurements/samples.md) (`components.tsv`) found 20 affected Lake runs, although only 19 differed in loss. Counting only losses or final weights misses some state changes.

In control panel A all 16 seeds differed in labels. Only 15 differed in the primary outcome. For seed `347412886843181284` the labels differed at steps 6 and 7, while all 64 loss words and both recorded states matched. Labels are a diagnostic outside the primary outcome. Across both control panels 31 runs differed in labels, 30 in the primary outcome, and 29 in final online weights. One run had matching final models and different Adam moments.

Ordinary losses differed in 507 Lake updates and 1,174 control updates. The largest absolute difference was below 0.000000038. On each task and CPU, the normal and guarded policies agreed on the final greedy choice for every live state in a full batch. The same held between processors. We did not test policy return, other batch sizes, other model shapes, or a policy that changes the replay stream.

## Cost of the Guard

These [timings](../../../../measurements/samples.md) (`timing.tsv`) include the live count, host reads, and transfer of complete returns when used. Each value compares the whole update with the mean of two ordinary update times for that seed. Intervals use ranks 8 and 25 of 32 paired ratios with a correction for all eight Arm comparisons. The last column compares Guard directly to Detached.

| Task | Ordinary Microseconds per Update | Guard Ratio and Interval | Detached Ratio | Guard over Detached |
|---|---|---|---|---|
| Lake | 124.8 | 1.002 [0.991, 1.010] | 1.024 | 0.975 |
| Cliff | 153.6 | 1.001 [0.994, 1.010] | 1.024 | 0.976 |
| Inventory | 126.5 | 0.999 [0.994, 1.010] | 1.028 | 0.971 |
| Control | 101.3 | 1.052 [1.045, 1.063] | 1.031 | 1.018 |

Only on the control does the last column compare the two label paths at every step. Elsewhere Guard often avoids the host read. On the Arm control, Guard added a median **5.2%** per update. Individual seed ratios ranged from 1.032 to 1.083. The table labels this result `unresolved` because the test specifically asks whether overhead exceeds 10%. No comparison crossed that threshold. The test does not establish equivalence. The first call in each block was included. Arm repeat medians were within 0.7% of one in every task and panel. One Lake repeat ratio fell to 0.651. Position medians for the control ranged from 1.045 to 1.070. Both Arm panels spent over 98% of elapsed time on CPU. The shared x86-64 host showed a Lake Guard ratio as low as 0.220 for one seed. Its timings are descriptive.

Per CPU the four blind arms each processed 8,192 optimizer updates with 24,743 ordinary live successors per network. Guard needed 2,112 extra successor evaluations per network and returned 10,560 host labels. Detached returned 32,768 host labels. Additional work included 12,672 resumed updates, 8,192 witness updates, and 6,336 diagnostic target calls. Guard repeated 1,091 interventions on recovery. This totals **53,632 optimizer updates** per processor before development and validation, which used another 3,352. A preliminary x86-64 development check before the freeze used 1,676 more. No tuning took place.

The [work table](../../../../measurements/samples.md) (`costs.tsv`) includes reset and replay times. Guard on Arm spent 1.049 seconds fitting across blind seeds, versus 1.041 for the first ordinary arm. Resetting fresh learners used 0.069 seconds, the resumed updates used 1.662 seconds, and the additional witness runs took 1.160 seconds. The [process totals](../../../../measurements/samples.md) (`panels.tsv`) were 7.793 seconds on Arm and 7.310 seconds on x86-64. They include formatting and local pipe traffic for state checks. Host parsing and digest generation added 0.393 and 0.478 seconds respectively. Development and validation added 0.542 and 1.065 seconds including digest generation. The preliminary check used another 0.805 seconds.

## What the Archive Verifies

The [state reader](state.rs) takes the public checkpoint apart on the worker. It maps each pair of Adam moments to the corresponding weight using the local parameter ID. At steps 31 and 64, both before and after recovery, `State::capture` requires the saved update count to match the learner. It checks `momentum.time` against that step for each of the four parameters and validates tensor ranks, shapes, and numeric types. Any violation stops the worker. The worker includes the validated step in every named tensor header. As a result, [the component table](../../../../measurements/samples.md) (`components.tsv`) has no separate clock column. The archived digests can be compared offline. Checking the original clock fields again requires a fresh run.

The worker sends the named tensors in sorted order through a local pipe. The parent process computes four SHA-256 digests on each host. Generated IDs and container file sizes are outside the comparison.

Each of the three distinct arms restored its own checkpoint into a fresh model on the same processor. The cut followed update 31, three steps after a target copy. The archive includes the loss words for all 33 later updates and the digests before and after recovery at both boundaries. All matched. The 384 restored checkpoints in the blind panels contained 19,963,392 bytes on Arm and 19,961,856 bytes on x86-64. The `checkpoint_bytes` column counts the checkpoints used for recovery only.

The [checkpoint byte totals](../../../../measurements/samples.md) (`costs.tsv`) differ only on Cliff. Both processors recorded 336,432 bytes in each of development and validation. In each blind panel, x86-64 recorded 48 checkpoints of 112,144 bytes. Arm recorded 45 of that size and three of 112,400 bytes. The larger checkpoints came from seed `9381866336468011361` in A and `16154303162720190453` in B. Three extra blocks of 256 bytes account for the 768-byte difference per panel and 1,536 bytes overall. All four state digests agreed at both boundaries.

The locked `Burnpack` writer aligns tensors to 256-byte boundaries and stores generated IDs. In an additional local diagnostic, 192 identical single updates with Cliff dimensions produced identical tensor bytes while the inner Adam record ranged from 55,824 to 56,060 bytes. The outer size stayed at 112,144 bytes. The original containers were transient, so the specific metadata or padding that caused the difference remains unknown.

The archive also contains the uninterrupted copy schedule, final choices, and three target reads for each exposure on the witness path. The [reviewer](review.py) compares these records independently. The worker directly checked resumed update numbers, copy flags, and final choices as well as witness losses and final state. Those extra checks require a fresh run for independent reproduction. The experiment did not transfer checkpoints between processors or compare every intermediate tensor. Agreement applies to these tested CPU builds.

## Reproduction

Run from the repository root with the [recorded sources](source.sha256) and [analysis files](analysis.sha256). Ordinary tests need no records. The full review requires all eight [record files](records.sha256) and verifies the tables byte for byte.

```sh
study=crates/bench/compare/compute/system/repair
python3 -BS "$study/test_review.py"
scripts/test/compute repair
python3 -BS "$study/review.py" --records DIR --sources
```

For a fresh run on each Linux CPU, use a new directory and the locked dependencies available to Cargo offline. The [runner](run.py) reuses the registered replay generator and control tasks from the preceding study. It reads no saved measurements.

```sh
python3 -BS crates/bench/compare/compute/system/repair/run.py archives/lab/local-repair
```

The builds used Rust and Cargo 1.101.0 with default CPU features. The processors were the shared machine [HW4](../../../../measurements/hardware.md) and the reserved machine [HW1](../../../../measurements/hardware.md) pinned to logical CPU 2. Both ran with one worker thread. The Arm libraries used cargo-zigbuild 0.24.0 and Zig 0.17.1. After compiler path remapping we replaced 132 remaining registry prefixes with equal-length neutral strings in read-only data. The executable digest was checked before running it.

An independent pass over the backup recomputed all 128 blind pairs using integer bit comparisons and rational timing ratios. A separate fresh x86-64 run reproduced the replay, reports, labels, state digests, and decisions for all 136 cases. This extra verification used 56,984 updates. Its timings are outside the experiment.
