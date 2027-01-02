# Can a Shared Value Offset Justify Its Cost?

**Keep the ordinary MLP.** Adding a learned value to all eight action scores improved mean return on Courier when both learners used the same settings. Two fixed schedules for the ordinary MLP earned more with a larger step size, averaged parameters, and extra updates budgeted from earlier timings. The [criterion for a library option](../../../../measurements/samples.md) (`summary.tsv`) failed. This test covers one additive recipe. It cannot choose a new default.

## Which Policies Were Compared?

The [protocol](protocol.md) assigns 48 paired histories to each condition. The digit in the task name gives the count of observed actions. Each history reveals either three or six of eight actions at every training state. All eight remain legal at every decision and backup. The two Courier conditions share histories, so they count as paired views of the same 48 draws. Pairs uses its own 48 histories. The three-stage tasks retain the earlier reward laws on new coordinates. Courier has a shared delivery payoff. In Pairs the optimal action values average to zero at each state, though early targets can still share a large negative term. Neither training transitions nor their successors can reach the 192 test states. Evaluation integrates movement and reward noise exactly over 64 unseen starts.

The additive head B and ordinary head Q14 both use a step size of 0.004 and copy the target network every 14 updates. Q7 copies every seven updates. Q14x and Q7x double the global step size to 0.008. The readout L deploys current parameters. U averages nine folded parameter vectors at scheduled dates. It can differ from averaging predictions. We compared B under L to every fixed combination of Q settings, readout, and budget. We also [recorded B under U](../../../../measurements/samples.md) (`policies.tsv`) for diagnosis.

Each optimizer step uses 192 replay rows. B stops at 120 and 288 updates. Q gets either those counts or 139 and 334. Every learner reuses the same 120 batches after the first pass. The additional updates buy no new samples from the environment.

## How the Comparison Changed

On Courier with three observed actions per state, the additive head B earned mean returns of 0.76430 and 0.80922 at the two stops. Uniform actions earn 0.47412 and optimal play earns 0.87420. The ordinary head Q with matching settings earned 0.75480 and 0.78258. Its larger step and averaged parameters at the extended budget gave 0.77581 and 0.81855 with the same target period.

The table gives B minus each listed Q policy as a fraction of the gap from uniform to optimal play. Positive values favor B. Each mean averages the two stops within each of 48 histories. The approximate two-sided 95% intervals use paired Student t limits with 47 degrees of freedom and Bonferroni adjustment across [all 48 comparisons](../../../../measurements/samples.md) (`pairs.tsv`). Severe counts include any history that lost at least 0.10 at either stop.

| Task | Q Control | Updates for Q | Mean | Adjusted Interval | Severe |
| --- | --- | --- | ---: | ---: | ---: |
| Courier3 | Q14 L | 120, 288 | +0.04518 | [+0.02421, +0.06614] | 1 |
| Courier3 | Q14 L | 139, 334 | +0.02607 | [−0.00012, +0.05226] | 3 |
| Courier3 | Q14x L | 120, 288 | +0.01470 | [−0.00997, +0.03938] | 4 |
| Courier3 | Q14x U | 120, 288 | −0.01014 | [−0.03313, +0.01284] | 5 |
| Courier3 | Q14x U | 139, 334 | −0.02603 | [−0.04895, −0.00312] | 6 |
| Courier3 | Q7x U | 139, 334 | −0.02516 | [−0.04619, −0.00413] | 8 |
| Courier6 | Q14 L | 120, 288 | +0.03179 | [+0.01849, +0.04508] | 0 |
| Courier6 | Q7x U | 139, 334 | −0.03641 | [−0.05425, −0.01857] | 12 |
| Pairs3 | Q14 L | 120, 288 | −0.00011 | [−0.00217, +0.00195] | 0 |
| Pairs3 | Q7x U | 139, 334 | −0.01663 | [−0.02148, −0.01177] | 0 |

On primary Courier3 the previous exploratory gain repeated against Q14 L at equal updates. Doubling the rate for Q narrowed the mean advantage of B. With averaged Q parameters the direction changed, though the interval still includes zero at equal updates. At the extended budget both target clocks favored averaged Q at the larger rate with intervals below zero. At that rate both clocks also favored averaged Q at **equal** updates on Courier6 and Pairs3 with intervals below zero.

Against extended Q14x U the two independent blocks of 24 on Courier3 gave −0.03347 and −0.01860. Five histories lost severely early and one late. The most severe single loss, −0.27346, was against extended Q7x U. Extended Q7x L had the largest count. Ten histories lost severely early and three late. No comparison had a severe loss at both stops in the same history. The protocol allowed at most two affected histories per comparison. It also required a mean above 0.01 and a positive one-sided 95% lower limit for every primary comparison. The weakest limit was −0.03703.

The [prediction errors](../../../../measurements/samples.md) (`policies.tsv`) illustrate why common value alone can mislead. On Courier3 at 288 updates B had lower mean squared error in the common component than Q14x U, 0.00751 against 0.01298. B had larger error in the centered action scores, 0.00330 against 0.00294. Only action differences determine the greedy decision.

## What Changed in Training

The [previous study](../duel/README.md) found the additive signal after exploring a different head on just 12 histories. We fixed the additive recipe B at learning rate 0.004 and hard target copies every 14 updates. We used fresh seeds and different coordinates. We left the former reserved panel sealed.

The ordinary MLP Q has 32 hidden ReLU units and eight actions. [B adds one scalar](../duel/models.rs) to each row of eight output weights and to the output biases. Each scalar starts at zero, so the initial models, scores, labels, and first losses match exactly. Both models can represent the same functions.

In the synthetic single-residual test, Adam first moved the selected bias by approximately two learning rates under B and one under Q. Under B it moved every other bias by one rate as well. B and Q give the same ranking after this update because the extra shift is common to every action. The shift can affect later backups and the errors driving shared hidden units. Doubling the global rate for Q changes its action contrasts too. The single-bias calculation makes no prediction about a full batch.

B trains 425 parameters and Q trains 392. B keeps its own optimizer, target, and copy clock. Folding the extra column into the output coefficients before projection gives a single ordinary 392-parameter deployment model. The folded model alone cannot resume training. A [synthetic checkpoint](main.rs) after step 129, between copies, reproduced the subsequent losses, parameter captures, and predictions. The test kept the replay bank, position, and averaging state outside the learner checkpoint.

## Did the Extra Updates Match Cost?

We locked the extended schedules using the [earlier timings](../../../../measurements/samples.md) (`../duel/costs.tsv`). The [new paired ratios](../../../../measurements/samples.md) (`coverage.tsv`) put median B training time at 1.119 to 1.166 times Q at equal updates across 24 cells. Extending Q cost 1.153 to 1.159 times its own usual budget. Its median ratio to B then ranged from 0.992 to 1.034. In individual cells 22 to 36 of the 48 histories reached the cost of B.

On Courier3 the [median training times](../../../../measurements/samples.md) (`costs.tsv`) in milliseconds were 75.54 and 180.35 for B. Q14x used 64.56 and 155.56 at equal updates and 74.80 and 180.43 with extra updates. The paired extended Q14x to B ratio had quartiles 0.932, 0.998, and 1.075 early and 0.941, 1.018, and 1.104 late. These are close median budgets with variable individual costs. Exact performance at equal time remains unknown.

Training time includes row preparation, loss reads, updates, and target handling. We measured snapshots, averaging, audit checks, model construction, and deployed evaluation separately. [By step 288](../../../../measurements/samples.md) (`traffic.tsv`) each learner had seen 55,296 current rows and 73,728 successor rows across the two networks. B combined the output coefficients 864 times in training. The current exported models took about 45 to 48 microseconds per evaluation of 192 states. Shared load, short timings, and fixed evaluation order limit timing comparisons.

The run used four single-threaded workers on [HW3](../../../../measurements/hardware.md) under Linux x86-64 with glibc 2.39 and Python 3.13.18. Each paired history ran in a fresh process. The offline release build used Rust 1.101.0 and Burn 0.22.1 with default CPU features. Collection of 720 fits and 233,856 updates took 40.37 seconds. Workers consumed 135.23 CPU seconds and the coordinator used 19.72 CPU seconds. Together these used 96.0% of the four CPU slots during collection.

## Checks and Reproduction

The [commitments](../../../../measurements/samples.md) (`lock.tsv`) bind the protocol, sources, executable, seed commitment, and job packet. The [reader](check_additive.py) reconstructs support, sampled movements and noise, replay order, initialization, first backups, target copy counts, and nine-model averages. It checks each return by backward induction and independent forward propagation. The worker enforces bitwise equality of the live model and its current folded export at each stop. The [scalar check](../../../../measurements/samples.md) (`checks.tsv`) covers 8,404,992 initial and deployed action scores. Its largest absolute discrepancy was about 0.000000451. No winner changed.

Run the analytical tests from the repository root. Use the measured source snapshot and restore the three archived files under `records/` to verify all tables.

```sh
g=crates/bench/compare/compute/history/additive
python3 -BS "$g/test_additive.py"
python3 -BS "$g/study_additive.py" --records "$g/records"
```

To retrain, use the same source snapshot and an offline Cargo cache. Rebuilt executables, compressed bytes, timings, and timing ratios may vary. The uncompressed observations and all deterministic summaries must agree.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/additive-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -BS "$g/build_additive.py" "$w/build"
python3 -BS "$g/test_additive.py" --worker "$w/build/worker"
python3 -BS "$g/study_additive.py" --build "$w/build" --workers 4 --records "$w/records" --retrained
```
