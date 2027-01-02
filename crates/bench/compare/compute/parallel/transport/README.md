# Holding the Predictor Fixed across CPU and GPU Trees

**Continue work on graph reuse. Keep tree placement conditional.** On [HW4](../../../../measurements/hardware.md), graph replay reduced time with either tree. With a captured predictor on both sides, keeping the tree on the GPU helped most with batches where every lane had work. The specialized CPU tree beat the GPU alternatives in many other settings. A stronger baseline changes the engineering decision.

The [protocol](protocol.md) tests a fixed Othello network, a familiar game, and new states. It follows the [affinity experiment](../affinity/README.md) with two changes. CPU trees may use exactly the prepared predictor or graph of the device tree. A [new sample](positions.md) includes 64 positions each at four and eight empty squares, including unavoidable losses. No outcomes entered sampling. All six [routes](interface.md) use the same search rule, the same blocking root predictor, and the same number of physical inference rows at each shape.

## What Saved Time

First compare with the ordinary CPU tree using blocking GPU prediction. The [observed ratios](../../../../measurements/samples.md) (`placement.tsv`) for the CPU tree with replay cover 0.433 to 0.445 on one host core and 0.410 to 0.429 on two for individual requests. For 32 roots they cover 0.604 to 0.646 and 0.596 to 0.619 respectively. These descriptive comparisons change both the inference path and graph reuse. The separate prepared control below isolates replay. It is slower than ordinary prediction in every cell by pooled time.

The ranges below cover pooled service time divided by the right-hand control's time, without subtracting any work. Each row has four cells per service size, crossing two game stages with two visit budgets. The last two columns count cells passing the [5% screen](criteria.md) for one and 32 roots respectively. Each count gives the result at measured cost followed by the [conservative check](qualification.md) that also deducts complete CPU padding waves. All counts require agreement on discrete decisions and work.

| Cores | Left / Right | One Root | 32 Roots | Passes for One | Passes for 32 |
| ---: | --- | --- | --- | --- | --- |
| 1 | GPU graph with waits / CPU tree with replay | 1.102 to 1.224 | 0.922 to 1.356 | 0 / 0 | 1 / 1 |
| 2 | GPU queue / CPU tree with replay | 0.918 to 1.082 | 0.853 to 1.256 | 1 / 0 | 1 / 1 |
| 2 | GPU queue / GPU graph with waits | 0.820 to 0.887 | 0.905 to 0.913 | 2 / 2 | 4 / 4 |
| 1 | GPU graph with waits / GPU queue | 0.463 to 0.515 | 0.666 to 0.883 | 4 / 4 | 4 / 4 |
| 1 | CPU tree with replay / CPU tree with prepared eager prediction | 0.379 to 0.396 | 0.537 to 0.574 | 4 / 4 | 4 / 4 |
| 2 | CPU tree with replay / CPU tree with prepared eager prediction | 0.370 to 0.386 | 0.551 to 0.573 | 4 / 4 | 4 / 4 |

The last two rows are secondary comparisons. They fix tree placement and transfers. All 16 cells clear 10% on the original times and pass 5% in every single omission. See the [full screen](../../../../measurements/samples.md) (`screen.tsv`) and [paired costs](../../../../measurements/samples.md) (`contrasts.tsv`). Replay can still pay extra waits, copies, and host scans. We have no lower bound on the best CPU implementation.

- **Tree residence.** Only batches of 32 at 32 visits and eight empty squares clear the conservative 5% screen against CPU replay under the corresponding GPU schedule on both CPU allowances. All 2,112 charged rows per 64 positions contribute to estimates. In contrast, with four empty squares at 128 visits, only 1,301 of 8,256 rows contribute to estimates. On individual requests there, the two-core queue ratio of 0.918 becomes 3.973 after removing complete CPU padding waves. That sensitivity check changes the inference count.
- **Individual delays.** Against the CPU tree with replay, the GPU queue on two cores took longer on 253 of 384 single requests. It lost by over 5% on 158. Each of the four cells carried a tail warning. At 32 roots, the corresponding counts were 25 and 16 out of 48, with warnings in two cells. These repeated timings share boards.
- **Wait policy.** The [gap per expansion wave](../../../../measurements/samples.md) (`placement.tsv`) shrank with two cores in all 48 cell and pair combinations. Queue time and its expansion remainder both fell. With two cores, all four 32-root cells clear 5% compared with a wait after each wave. None clears 10%. On single requests at 32 visits, one process lost at both stages. At board 52 a specific queue request took 2.32 times the wait-based service time. A pooled mean or even a paired 95th percentile can miss that loss.
- **Scope.** An allowance of two cores can change how the runtime schedules work. We did not identify the behavior of individual threads. Six pairs on one host cannot establish an effect on other drivers, models, or hardware.

## Decisions and Counterexamples

All 88 [directed comparisons](../../../../measurements/samples.md) (`agreement.tsv`) agree on actions, visit vectors, active events, row counts, and exact outcomes. Only 40 agree on every returned number. The largest difference in an improved action probability is below 1.38 × 10⁻⁶. Each timed request reproduces its own audit columns. Only the audit process on core A records the active events.

| Empty Squares | Visits | Optimal / 64 | Severe Losses | Mean Regret | Rows Used for Estimates / Charged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 63 | 1 | 0.03125 | 1,145 / 2,112 |
| 4 | 128 | 64 | 0 | 0 | 1,301 / 8,256 |
| 8 | 32 | 61 | 1 | 0.0625 | 2,112 / 2,112 |
| 8 | 128 | 61 | 2 | 0.078125 | 7,588 / 8,256 |

These are the two full batches per game stage. The single-root sample overlaps them. With eight empty squares at 128 visits, 7,788 active rows include 200 terminal rows. The 7,724 expansions exclude the 64 initial roots. In every case at least one optimal move received a visit. A visit need not secure the final decision. At 32 visits the losses in board order were 2 at index 8, 1 each at 65 and 66, and 2 at 118. At 128 visits only 66 and 118 retained their losses, while 119 changed from optimal to a two-unit loss. See the [counting rules](quality.md) and [quality table](../../../../measurements/samples.md) (`quality.tsv`). An [independent replay of the final choice](../endings/README.md) found that the largest Q over visited moves recovered none of the seven errors and added seven units of regret.

Two independent exact solvers agree on all 544 legal moves. The [exact CPU reference](exact.md) solves every request from its boards. Its warm request median was lower in every [one-core comparison](../../../../measurements/samples.md) (`timing.tsv`), with ratios of search time to exact time starting at 61.98. Even the closest was 32 roots, 32 visits, eight empty squares. This comparison is descriptive. The solver always ran first on core A. It supplies exact actions, without policy targets. The [exact table](../../../../measurements/samples.md) (`exact.tsv`) includes first use. [Verification costs](../../../../measurements/samples.md) (`overhead.tsv`) include a separate full labelling pass.

## Cost and Reproduction

The [resource table](../../../../measurements/samples.md) (`resources.tsv`) charges the double audit, warm requests, and timed requests. Six timing processes used 95.03 CPU seconds with a one-core allowance and 124.59 with two. Their combined elapsed times were 96.34 and 86.42 seconds. Mean board activity was 35.6% and 39.7%. Sampled memory peaked at 188 MiB in both timing groups and 196 MiB during audit. [Inference buffers](../../../../measurements/samples.md) (`storage.tsv`) cover a smaller component. These board readings include all users. The 100 ms sampler does not observe the peak of every short allocation.

Use `scripts/test/parallel` for offline synthetic checks. With the [measurement tools](../../../../measurements/README.md) and the `compute-transport` archive, `scripts/test/compute transport` reconstructs all ten tables on a CPU. The original [claim](../../../../measurements/samples.md) (`claim.json`) and [digests](source.sha256) identify the worker and inputs. The separate upload test with synthetic weights ran on the registered GPU using test binary SHA-256 `9e948f7e12da8239c636d304fd5b053b95c7e2e5c02133c1542d6d92773ca6fd`.

For a fresh hardware repeat, restore or regenerate `final.f32` from the [training procedure](../endplay/training/README.md). Use the same offline CUDA build dependencies as the [resident comparison](../resident/README.md). Set `model` to the weights and `a`, `b`, and `sensor` to three logical CPUs on distinct physical cores.

```sh
q=crates/bench/compare/compute/parallel/transport
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/transport.XXXXXXXX")
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -BS "$q/build.py" --work "$w/build" --check
nice -n 10 python3 -BS "$q/experiment.py" repeat --build "$w/build" \
  --cpus "$a" "$b" --sampler "$sensor" --model "$model" --output "$w/records"
python3 -BS "$q/recheck.py" --fresh --records "$w/records" --out "$w/tables"
```

New clocks stay in that work directory. The fixed [panel and order keys](../../../../measurements/samples.md) (`reveals.json`) reproduce the registered requests. The next question is whether a safe reusable predictor benefits another model at the same total cost, including preparation, synchronization, and the cost of any trained weights.
