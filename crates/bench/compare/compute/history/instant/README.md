# Removing the Frozen Network on Sparse Replay

**The immediate backup saved about a quarter of the measured core training time. Neither task cleared the return and tail requirements.** Keep the public defaults. The practical finding is narrower. If a CPU learner already copies the target every step, it may be able to reuse one online projection without changing any decision.

## Identity and Scope

The [private H1 path](immediate.rs) evaluates each live successor once. With equal weights, the Double DQN evaluation of the online winner equals the online maximum. Ties still use the first legal action. Labels are fixed for the gradient in both paths. A single projection changes the cost. Choosing a different copy interval can change both decisions and future labels.

The [test](checks.rs) checked the optimizer state including both moments, training labels, losses, gradients, and selected actions on all 2,688 steps across two tasks and two objectives. The reference copied after each update. Immediate training resumed at seven points per trajectory. Independent standard fits also checked copies every 7, 14, and 28 steps on Recovery under Huber. The first fit of each task and stage retained online and frozen weights. Every retained date allowed a target check for F, including the unchanged initial target at 14 and 21 and copies at 28 and 42. F has 23 and 47 copies at the two budgets. The intervening weights were not recorded at every update.

This implementation keeps the [previous sparse training design](../lag/protocol.md#paired-fits) and uses fresh seeds. Each update has one observed action per start while all three remain eligible for deployment and bootstrapping. The online model uses a network with three inputs, 32 hidden units, and three outputs, Adam at 0.004, and discount 0.95. H means unit Huber and Q means half the squared residual. U averages nine online checkpoints for inference. The experiment covers one phase, one learning rate, two previously studied tasks, and 30 familiar starts. It provides no evidence on new states or on the other components of a parallel learning system.

## What the Screen Found

The [development scores](../../../../measurements/samples.md) (`development.tsv`) fixed [each selection](../../../../measurements/samples.md) (`selected.tsv`) on 64 fits per task. Hold the objective fixed and H1 and H14 each have 16 readouts. A delayed hard-copy search within one objective has 64 candidates. I jointly selects one of the 32 immediate candidates. C selects one of the 128 delayed candidates. The larger search has both more opportunities and more selection variance. All shared the same development labels. P selects one of three planners.

The table gives [exact discounted return](../../../../measurements/samples.md) (`policies.tsv`) on the observed starts over 128 **new** paired fits per task. The final columns show paired changes of I against C. A severe decline is a change at or below −0.025. Differences of magnitude at most 1e−10 count as ties. Each row has its own denominator of 128 independent seed pairs. Budgets use the same fits.

| Task | Updates | H1 H U | H14 H U | H1 Q U | H14 Q U | I | C | Severe Declines | Worst Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 336 | 0.99427 | 0.99525 | 0.99381 | 0.99502 | 0.99336 | 0.99476 | 7 | −0.06212 |
| Recovery | 672 | 0.99862 | 0.99957 | 0.99783 | 0.99932 | 0.99774 | 0.99987 | 9 | −0.05713 |
| Throughput | 336 | 0.11323 | 0.11239 | 0.11327 | 0.11238 | 0.11277 | 0.11311 | 5 | −0.07061 |
| Throughput | 672 | 0.11490 | 0.11479 | 0.11501 | 0.11441 | 0.11501 | 0.11459 | 2 | −0.09176 |

The [64 paired comparisons](../../../../measurements/samples.md) (`screen.tsv`) retain duplicate choices. The first and second columns of split estimates use offsets 1 through 64 and 65 through 128. The bottom 5% average uses seven changes. The [opportunity filters](../../../../measurements/samples.md) (`filters.tsv`) give the comparison numbers from the [protocol](protocol.md#paired-work-and-choices), with an extra guard against the best delayed Huber choice for tuned immediate training. A dash marks an unused guard. Mean and risk flags require every comparison in that row to pass. The [final screen](../../../../measurements/samples.md) (`summary.tsv`) also requires both budgets to pass and the same loss to win for tuned H1.

- Under H and U, H1 lost to H14 by 0.00098 and 0.00095 on Recovery. It gained 0.00085 and 0.00012 on Throughput. Throughput gains against tuned delayed H were 0.00012 and 0.00031. A positive mean alone cannot settle the choice.
- On Recovery, I selected Q at 336 and H at 672, missing the same-loss requirement. On Throughput both winners used Q, but they lost severely against C on five then two fits. The 672-step mean gain of 0.00041 coexisted with the largest decline in the table.
- With H14 and U, Q had lower mean return than H in all four cells. Even the strongest delayed Q readout beat the corresponding H search in only one cell, by 0.00016.
- With H1, U beat the final checkpoint in mean return in all eight cells across objectives. Gains ranged from 0.00140 to 0.00837, with one to twelve severe declines in each cell. This final-checkpoint comparison does not replace the tuned controls.

All three opportunities missed the [development criteria](protocol.md#stop-and-independent-test). We stopped before opening independent test seeds. A failed screen gives no equivalence result.

For **the same H1 H U policy** the severe count changes with the reference. Each column below counts declines out of 128 paired fits.

| Reference | Recovery 336 | Recovery 672 | Throughput 336 | Throughput 672 |
| --- | ---: | ---: | ---: | ---: |
| H14 H U | 2 | 4 | 1 | 2 |
| Tuned delayed H | 3 | 7 | 5 | 3 |
| H1 H final checkpoint | 12 | 9 | 5 | 3 |

The tuned comparison also missed its mean tolerance in all four cells. No single extreme case determined the decision. The identity with a copy after every update remains useful for a separately validated optional implementation.

## What the Gradient Saw

The [fit table](../../../../measurements/samples.md) (`fits.tsv`) averages quantities across the seeds in each cell. The clipped count is the number of rows with absolute residual **strictly above one** on that trajectory. This identifies where H clamps the slope and where Q would differ from H on the same input. The two objectives can subsequently follow different trajectories. There is no additional global gradient clipping in the [CPU optimizer](../../../../../burn/src/_matrix/fit.rs).

Among the 2,580,480 rows of each 672-step screen cell, H1 with H crossed the threshold on 102,614 rows on Recovery and 3,913 on Throughput. These crossings affected all 128 Recovery fits and 120 Throughput fits. A low fraction of rows need not mean a low fraction of affected learners. H1 under Q crossed the threshold on 98,346 and 3,553 rows. The average of the per-fit maximum pre-Adam gradient norms on Recovery was 0.632 for H and 0.889 for Q.

The [implementation](clock.rs) checks each applied slope against the actual residual times the single-precision reciprocal of 30. Every archive review checks that measured Q loss is at least Huber and exactly equals it on histories with no threshold crossing. The [independent audit](signals.py) checks the tape, planners, copy counts, and unsupported backup totals on all fits. For the first fit per task and stage it evaluates stored weights independently, checks the next live greedy actions and all 30 threshold bits at each of 20 preceding dates, and rebuilds the readouts. Deployment agreement and gap error need scores. We report a dash for planners that retained only actions.

## Training and Evaluation Cost

Each update has 20 live successor rows. H1 projects 6,720 or 13,440 such rows per fit at the two budgets. The double path projects twice as many. At 672 steps all paths also project 20,160 current rows. A fixed U choice still needs one deployed model and one prediction per state. H1 releases the frozen model's 227 single-precision weights, or 908 bytes, immediately after the runner allocates them. This lowers persistent storage. It does not remove the initial allocation or the work buffers. A running average adds 1,816 bytes of parameter storage.

The [measurement table](../../../../measurements/samples.md) (`costs.tsv`) gives instrumented times on two single-threaded workers on [HW8](../../../../measurements/hardware.md) using glibc 2.39 and Python 3.12.3. Within each fit add the cumulative optimizer and target-work clocks. The first includes initialization and the first witness read when applicable. The second includes checks for scheduled copies even for H1. Other per-step audit work, prediction, and export are separate. Q computes the common Huber diagnostic as well as its own objective. Compare the clocks **within** an objective. Medians below use milliseconds and pool the 256 screen fits across tasks. The last column uses the median of paired relative reductions, each relative to H14.

| Updates | Loss | H1 Core | H14 Core | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 336 | H | 2.199 | 2.956 | 25.26% |
| 336 | Q | 2.205 | 2.950 | 25.32% |
| 672 | H | 4.426 | 5.908 | 25.22% |
| 672 | Q | 4.443 | 5.906 | 24.96% |

The following medians separate the 672-step costs in microseconds. For the averages and forecasts, sum the charges of **both** windows before taking the median over fits. The subtotal includes all six clocks including capture. Each column is a separate median.

| Model | Optimizer | Feedback | Exports | Averaging | Forecasts | Capture | Subtotal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 H | 4,378.5 | 47.9 | 10.1 | 13.4 | 58.5 | 357.8 | 4,879.8 |
| H14 H | 5,855.2 | 52.7 | 10.3 | 15.0 | 62.8 | 359.7 | 6,361.1 |
| H1 Q | 4,394.7 | 48.0 | 10.2 | 13.6 | 68.2 | 351.0 | 4,896.1 |
| H14 Q | 5,851.5 | 52.7 | 10.2 | 14.9 | 57.9 | 351.1 | 6,348.7 |

The two horizons share one replay and 15 export dates. Window-specific prediction clocks include selected duplicates. At 672 updates the separate capture median ranged from 351 to 360 µs for the four methods above. The shared setup clock includes sampling and table work. Time each experiment separately from deployment. The measured reduction excludes shared setup, export, inference, and audit.

Development used 1,280 fits and 7,741,440 independent evaluation samples. The extra 64- or 128-choice search needs four or eight fits per development seed. The corresponding H1 searches need one or two. With U and a fixed clock no extra selection samples are needed. Screening used 2,560 fits with exact offline evaluation. See the [sample and score totals](protocol.md#costs-and-integrity).

| Stage | Collection Seconds | Worker CPU Seconds | Coordinator CPU Seconds | Largest Child KiB |
| --- | ---: | ---: | ---: | ---: |
| Development | 8.764 | 12.821 | 4.291 | 40,392 |
| Screen | 13.843 | 23.233 | 3.725 | 34,164 |

The collection clock runs across all ten methods, from starting workers through writing and compressing the records. The full commands took 9.023 and 14.069 seconds, including process startup and output checks. These are the observed end-to-end collection times for the paired experiment. No standalone end-to-end H1 speedup was measured. The largest child figure is a high-water mark for one child process. The coordinator includes compression. A first independent development review took 64.80 s including 19.45 s to draw evaluation labels and 3.91 s for policy scoring. Rechecking both stages in parallel took 66.49 s and 128.39 CPU seconds. Screen policy scoring used 4.64 s. A local calculation checked all 64 paired means and severe counts again using direct action maxima and a separate backward solver.

## Reproduce

Use Python 3.11 or newer on Linux. Ordinary tests need no records. Archive review needs all six [registered files](records.sha256) at the supplied location. It also verifies the [source](source.sha256) and [seed commitments](seeds.sha256).

```sh
g=crates/bench/compare/compute/history/instant
python3 -BS "$g/test_instant.py"
python3 -BS "$g/study_instant.py" --records "$g/records" | diff -u "$g/summary.tsv" -
```

For independent retraining start from the [matching source inputs](rust.sha256) and a populated offline Cargo cache. The private build reused the previous release dependencies and took 259 s on one CPU with Rust 1.101.0 and no custom Rust flags. We replaced local diagnostic paths with neutral equal-length identifiers before testing the [collection binary](worker.sha256). The comparison for a new build permits a fresh binary and new timings. All [deterministic observations](observations.sha256) and score tables must match. CPU arithmetic can affect exact reproduction.

```sh
g=crates/bench/compare/compute/history/instant
mkdir -p archives/lab
w=$(mktemp -d archives/lab/instant.XXXXXXXX)
export CARGO_TARGET_DIR="$PWD/$w/target" CARGO_BUILD_JOBS=1
python3 -BS "$g/compile_cpu.py" "$w/build"
"$w/build/worker" lag:: --test-threads=1
python3 -BS "$g/study_instant.py" --build "$w/build" --workers 2 \
  --records "$w/records" --retrained
```
