# Sharing Value Across Eight Actions

**Stop the centered head at development.** On Courier the centered head D improved mean return over the ordinary MLP Q on previously unseen positions. The simpler additive head B did better than D, even at the same learning rate and target clock. This failed the [expansion rule](../../../../measurements/samples.md) (`summary.tsv`). The independent screen remains sealed. No default change follows from this experiment.

## What the Policies Earned

At each position the learner saw payments for three of eight compass actions. The same five actions stayed absent throughout each history. All eight remained legal for greedy decisions and Double DQN backups. Each task used 12 independent histories with the same replay and starting scores across methods. The delivery reward in Courier includes a large common component. On Pairs opposing quotes make the **optimal** action mean zero. Early targets on Pairs can still have a common negative component from the opportunity cost. The tasks differ in several respects, so a difference between them cannot isolate the effect of common value.

We [selected](../../../../measurements/samples.md) (`selection.tsv`) a single recipe per head from two step sizes, two target clocks, and two ways to export a policy. Selection used all 49 training positions across both tasks and stops. Each winner used Adam at 0.004 and the current model. Q copied the target every seven steps. B and D copied every 14. The alternative export averaged nine parameter vectors. Nonlinear hidden features and changing output weights make that different from averaging nine predictions.

These [mean discounted returns](../../../../measurements/samples.md) (`policies.tsv`) use all 42 development positions with a new first coordinate. None occurred in replay or as successors. The same histories determined selection and interpolation results. A separate grid with two new coordinates was reserved for the unopened screen.

| Task | Updates | Q | B | D | Optimal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Courier | 120 | 0.71844 | 0.74214 | 0.72903 | 0.87387 |
| Courier | 288 | 0.76940 | 0.78735 | 0.77731 | 0.87387 |
| Pairs | 120 | 0.29512 | 0.29318 | 0.29383 | 0.33589 |
| Pairs | 288 | 0.31260 | 0.31369 | 0.31181 | 0.33589 |

## Paired Effects

A unit of score is the gap from uniform play to optimal play, 0.44859 on Courier and 0.92286 on Pairs. The [paired estimates](../../../../measurements/samples.md) (`pairs.tsv`) average the two stop differences within each history. Normal intervals use a 95% family level with Bonferroni adjustment across ten comparisons. Selection and small samples make them descriptive. A severe loss counts once per history if the score falls by 0.10 or more at either stop.

| Task | Difference | Mean Score Change | Adjusted Interval | Worst Stop | Severe Losses |
| --- | --- | ---: | --- | ---: | ---: |
| Courier | D minus Q | +0.02062 | [−0.01449, +0.05574] | −0.11810 | 1 |
| Courier | D minus B | −0.02579 | [−0.04372, −0.00787] | −0.11350 | 1 |
| Pairs | D minus Q | −0.00113 | [−0.00592, +0.00366] | −0.01349 | 0 |
| Pairs | D minus B | −0.00067 | [−0.00442, +0.00309] | −0.01342 | 0 |

Courier required D to trail B by less than 0.005. At 288 updates B also had lower mean squared error in the common value (0.00431 versus 0.00671) and the centered scores (0.00465 versus 0.00543). At observed Courier states the three selected learners chose missing actions about 62% to 63% of the time at that stop. The fixed support gives shared updates scope to help or harm those actions.

An exploratory subtraction of the two Courier contrasts gives B minus Q of +0.04641. With both clocks fixed at 14 and both exporting the current model, the difference was +0.04502. With both clocks at seven it was +0.04566. The corresponding means under parameter averaging were +0.04254 and +0.03461. These patterns suggest testing the additive branch separately. They give no independent evidence of improvement on another grid. On Pairs, B minus Q with the selected recipes was −0.00046.

At the fixed 14-step clock and current readout, halving the learning rate of D to 0.002 reversed its advantage against Q on Courier. The mean normalized difference fell to −0.06489 against Q and −0.10990 against B. Six histories lost severely against Q and nine against B. Effective step sizes matter here.

## What the Update Changes

The [protocol](protocol.md) tests a narrow version of [the dueling network](https://proceedings.mlr.press/v48/wangf16.html). The three heads use one shared 32-unit ReLU layer. Each has the same set of representable Q functions. For a row of eight action coefficients A, Q uses A, B uses A + V, and D uses A + (V − mean(A)). B and D each learn a separate scalar V per row, including the bias. B controls for the additional parameters and the shared update. The original paper also considers separate nonlinear streams.

The [implementation](models.rs) combines the output weights before projecting the hidden units. D starts V at the row mean computed by the same reduction. This matches the initial MLP exactly. During training the reduction remains in the gradient graph. At deployment all three choices use one ordinary MLP with 392 parameters. B and D train 425 parameters each. Resuming a fit requires the original training head and checkpoint.

On a synthetic example with one positive target and a zero model, the first Adam step moved the chosen bias by 1.000, 2.000, and 2.750 times the learning rate for Q, B, and D. Each other bias moved by 0, 1.000, and 0.750 times the rate. The small deviation from these rounded values follows from Adam's epsilon. With D at half the rate the first contrast change approximately agrees. This calculation concerns one residual. It does not match the induced updates on a full batch.

The alternative calculation that subtracts the mean after projecting the features changed 996 of 2,184 initial float32 scores for the synthetic D example. The largest absolute difference was about 0.000000060 and no winner changed. The measured learner always combines coefficients before projection. Its exports use that same order.

## Work and Timing

The [work table](../../../../measurements/samples.md) (`traffic.tsv`) counts training and exports for each trajectory. By 288 steps each had 42,336 current rows and 56,448 successor rows across the two networks. B and D transformed the output parameters 864 times during training. D also reduced 28,512 rows of eight coefficients. The paired averaging schedules together required 17 distinct captures. The first ten were taken by step 120 because one later averaging date fell at step 96. Diagnostic projections and folded policy evaluation were separate.

[Median cumulative training times](../../../../measurements/samples.md) (`costs.tsv`) at rate 0.004 and period 14 were 128.48 ms for Q, 148.90 ms for B, and 162.82 ms for D. The selected Q with period seven took 129.01 ms. A single evaluation of 273 states using each current model at period 14 took about 55 microseconds. Training budgets matched in updates. Equal-time quality remains unknown.

The four-worker CPU run used [HW3](../../../../measurements/hardware.md) on Linux x86-64 with glibc 2.39 and Python 3.13.18. The locked offline build used Rust 1.101.0 and Burn 0.22.1 with default CPU features. Each history ran in a fresh single-threaded process. Collection of 288 trajectories took 12.86 seconds. Workers used 43.95 CPU seconds and the coordinator used 4.75 CPU seconds, together about 94.7% of the four available CPU slots during collection. Short timing samples and shared hardware limit comparisons.

## Checks and Reproduction

The [commitments](../../../../measurements/samples.md) (`lock.tsv`) bind the two sets of seeds, protocol, executable, and development plan. The [reader](check_duel.py) checks replay draws, initial weights, backups, dates, folded averages, and scores. An independent forward flow calculation checks every expected policy return from backward induction. The [scalar checks](../../../../measurements/samples.md) (`checks.tsv`) covered 2,568,384 scores. The maximum absolute difference was below 0.00000033. No greedy choice changed. A synthetic checkpoint taken after step 129 gave identical subsequent losses, snapshots, and predictions.

The frozen [summary](../../../../measurements/samples.md) (`summary.tsv`) uses the heading `additive` twice. Column two names the selected B recipe. Column seven records the failed D versus B condition. Use [the selection table](../../../../measurements/samples.md) (`selection.tsv`) for named recipe lookup.

From the repository root run the analytical checks. With the measured source snapshot and three archived development files restored, compare all recorded results with the published tables.

```sh
g=crates/bench/compare/compute/history/duel
python3 -BS "$g/test_duel.py"
python3 -BS "$g/study_duel.py" --records "$g/records"
```

To retrain use the measured source snapshot and a populated offline Cargo cache. Executable digests, compressed bytes, and timings can vary. Uncompressed observations and deterministic tables must agree.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/duel-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -BS "$g/build_duel.py" "$w/build"
python3 -BS "$g/test_duel.py" --worker "$w/build/worker"
python3 -BS "$g/study_duel.py" --build "$w/build" --workers 4 --records "$w/records" --retrained
```
