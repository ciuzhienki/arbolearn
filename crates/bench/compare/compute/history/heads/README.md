# Sharing Q Features or Reusing Frozen Outputs

**Keep the complete target model.** Sharing an encoder with a delayed output layer changes the Bellman target. In the small networks used here it can also increase training storage. For a fixed finite replay, an owner of the target updates has another option. It can retain the exact scores of a synchronized model. We study that option separately from the algorithm that learns several heads.

## What the Published Method Does

[Vincent et al.](https://arxiv.org/abs/2506.04398) distinguish two changes. In [Algorithm 1 and Section 4](https://arxiv.org/pdf/2506.04398#page=4), K = 1 uses a live feature extractor with a saved output layer. For K > 1 the same batch trains K consecutive approximations to the Bellman operator. There are K + 1 heads, numbered 0 through K. Only the parameters of head zero stay fixed between shifts. Its predictions can still move with the features.

We checked the [authors' DQN code](https://github.com/theovincent/iS-DQN/blob/ff022b472aa2c535452d5156e8fb1f5eddfec783/slimdqn/networks/isdqn.py#L31-L138) against the paper.

- The final layer produces all heads. The network processes current and next observations together. Each head k above zero regresses its sampled action on a stopped target using the maximum from head k − 1 at the successor. The loss sums the K batch means of squared errors. Sharing gradients through the current features couples these regressions.
- A shift assigns each head below K its right neighbor's weights and bias, leaving head K in place. The code initializes Adam over the packed parameters. It shifts the output parameters without moving the optimizer state. Preserving moments by position differs from moving moments with weights.
- The behavior policy draws an online head uniformly on each decision. Exporting one fixed head for deployment changes this policy. Averaging the scores before choosing can also change its action probabilities.

The [training loop](https://github.com/theovincent/iS-DQN/blob/ff022b472aa2c535452d5156e8fb1f5eddfec783/experiments/base/dqn.py#L28-L53) schedules updates and shifts by interactions after warm-up. The [launcher at that revision](https://github.com/theovincent/iS-DQN/blob/ff022b472aa2c535452d5156e8fb1f5eddfec783/launch_job/atari/launch.sh#L1-L46) selects an analysis job with K = 1. Its defaults differ from the [README example](https://github.com/theovincent/iS-DQN/tree/ff022b472aa2c535452d5156e8fb1f5eddfec783#readme). The comparison here uses the algorithm and class definitions. We did not execute the external code.

The paper reports a gain at K = 9 for a normalized convolutional network in [Figure 3](https://arxiv.org/pdf/2506.04398#page=5). Its metric integrates performance over frames. The [computational comparison](https://arxiv.org/pdf/2506.04398#page=17) gives no general guarantee of lower time per step. Our calculations below concern different shapes.

## Which Questions Remain Open?

The [Burn learner](../../../../../burn/src/dqn.rs) defaults to Double DQN, Huber regression, Adam and a hard copy every 100 successful optimizer steps. Its two networks start identical. In the published class a single initializer fills all output columns. We found no explicit copy of an online head into head zero at initialization. A controlled comparison must specify this difference. An adaptation using Double selection would also change the paper's backup.

The earlier [instant study](../instant/README.md) removed target lag. [Lag](../lag/README.md) changed the time distribution of complete target weights. [Stitch](../stitch/README.md) connected transitions inside a batch. None of those evaluates parallel Bellman losses on shared features.

- [Counterexamples](proof.md) show why K = 1 can change decisions even at fixed online predictions. A two-state calculation isolates feedback through changing features. A chain gives K > 1 a real advantage over a long delay, yet an immediate backup reaches the same reward as early as any K.
- [Storage and computation](costs.md) identify two distinct opportunities. Many heads are affordable when the encoder is expensive relative to a head. Exact output reuse is attractive when many queries repeat before the next target update.
- The [private CPU check](protocol.md) reuses a prior experiment's projection table. It tests the extra work at a synchronization boundary. The ordinary learner, its public target model, and all default algorithms are unchanged.

Defer a training panel with multiple heads until a workload combines expensive shared features, delayed feedback, poor performance from well-tuned immediate backups and no cheaper exact table. Preserve an independent whole-task comparison. A new random seed on this chain cannot establish transfer.

## Private CPU Development Result

**Stop the timing screen.** Only Lake exceeded 1.05 against both the old cache and the unconditional indexed control at each period. At the main period of two, the repeated control also exceeded its allowed timing difference on Cliff and Lake. No additional timing, validation, or blind run followed. This result concerns how to reuse the same predictions and gives no return evidence about shared heads.

The [registered summary](../../../../measurements/samples.md) (`summary.tsv`) uses total time including preparation, model export, and teardown. Ratios divide reference time by the proposed owner's time. Larger values favor the owner. A and B invoke identical old cache code. The [independent reconstruction](audit.py) uses decimal logarithms to check all ratios and decisions. Its final two columns in the table below isolate the updates **after** inspecting total time. Each phase has its own geometric mean.

| Period | Task | Cursor | Always Recompute | Old Cache | A/B | Update Ratio | Update A/B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Cliff | 1.499 | 1.096 | 1.036 | 0.947 | 1.116 | 0.956 |
| 2 | Lake | 1.408 | 1.093 | 1.108 | 1.130 | 1.178 | 1.062 |
| 2 | Inventory | 1.486 | 1.033 | 0.982 | 0.994 | 1.132 | 0.997 |
| 7 | Cliff | 1.570 | 1.084 | 1.022 | 1.040 | 1.052 | 1.041 |
| 7 | Lake | 1.472 | 1.091 | 1.065 | 0.962 | 1.094 | 1.009 |
| 7 | Inventory | 1.677 | 1.081 | 1.042 | 1.003 | 1.085 | 1.008 |

The [phase breakdown](../../../../measurements/samples.md) (`phases.tsv`) gives a reason to separate training from setup. At period two, Inventory updates took 10.194 ms with the old cache and 9.001 ms with the owner. Preparation took 10.723 and 12.286 ms respectively. Total time went from 21.373 to 21.766 ms. On this task the old cache divided by the owner changed from 0.943 to 1.022 with the order reversal. A reused plan might amortize preparation differently. One history per task and two timings per letter cannot establish that benefit. The ratios against Cursor include the earlier work on repeated states.

All six checks reproduced the cursor's training state and every timed path passed the loss and model comparisons. Across 12 timed fits the owner performed zero extra frozen projections. The original cache accumulated 2,592 such projections in 24 fits. The unconditional control used 4,032 in 12 fits. The cursor has no indexed projection counter. The 60 timed fits and 24 correctness runs together used 28,224 updates over three paired histories. Repeated fits are timing controls.

### Resources and Verification

The six sequential processes ran on one logical CPU of [HW4](../../../../measurements/hardware.md) under Linux x86-64 with glibc 2.44, Python 3.15.3, and Rust 1.101.0. We pinned the worker to CPU 13 at nice 15 with one Rayon thread. Concurrent CUDA compilation on CPUs 5 and 8 could affect timings. No GPU executed the study. The six child processes consumed 3.785 CPU seconds over 4.112 seconds. Timed regions totaled 2.687 seconds. Including collection and verification inside the run, the command used 3.96 CPU seconds and 4.31 seconds of wall time. Peak resident size reported for the command was 64,356 KiB. This is a high-water mark across the run, with no per-arm attribution.

Two offline release builds reused the dependency cache. The prototype took 73.99 seconds of wall time and 127.73 CPU seconds. After review the final build took 64.32 seconds and 109.79 CPU seconds. The latter checked failed attempts in all three ownership states, matched sync settings, and verified timed results outside each timer. Only the final binary collected timings.

Use the [registered source inputs](source.sha256) and [private build instructions](protocol.md#admission) for new measurements. To check archived results without fitting, restore the six JSON records into a single directory and run these commands.

```sh
d=crates/bench/compare/compute/history/heads
python3 -BS "$d/panel.py" --records "$d/records" | diff -u "$d/summary.tsv" -
python3 -BS "$d/audit.py" --records "$d/records" | diff -u "$d/phases.tsv" -
```

## Reproduce the Calculations

Run with Python 3.11 or later. These commands require no archived data or compiler. The tests use exact fractions for the feedback examples and enumerate the timing of Bellman updates. All reported arithmetic counts are analytic.

```sh
d=crates/bench/compare/compute/history/heads
python3 -BS "$d/test_heads.py"
python3 -BS "$d/heads.py"
python3 -BS "$d/opportunity.py"
```
