# Lower Successor Values in Sparse Replay

Keep the existing Double DQN default. Taking the maximum after a minimum over the online and target scores gave seven positive mean changes in eight primary comparisons. **None of the eight adjusted intervals excluded zero.** The rule costs an extra online projection relative to DQN, saves no projections against Double DQN, and still incurs large losses on individual fits. The screen gives no cost or reliability reason to add a learner option.

## Unseen States

Each row uses 96 new paired seeds on the 16 hidden coordinates. Q denotes DQN, D denotes Double DQN, M takes the minimum for each action before maximizing, and P is a planner with the same observations. Stars refer to [balanced development selection](../../../../measurements/samples.md) (`selected.tsv`). Absolute misses count fits where M* loses at least 0.025 to the exact optimal policy in mean discounted return. Regret averages the loss of the first action followed by optimal play. The [policy matrix](../../../../measurements/samples.md) (`policies.tsv`) includes all fixed controls, ranking agreement, action gap errors, and stage zero starts.

| Task | Steps | Q* | D* | M* | P | M* Regret | Absolute Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 336 | 0.956990 | 0.957604 | 0.957641 | 0.958003 | 0.019501 | 70 |
| Recovery | 672 | 0.958483 | 0.960230 | 0.960139 | 0.956422 | 0.018562 | 68 |
| Throughput | 336 | −0.011826 | −0.011971 | −0.011728 | −0.026367 | 0.025113 | 75 |
| Throughput | 672 | −0.008149 | −0.008292 | −0.007755 | −0.025433 | 0.022864 | 72 |

The following changes subtract the stated control from M*. The approximate 95% intervals use a two-sided Student critical value of 2.79665 with 95 degrees of freedom and Bonferroni correction for eight means. Results condition on the development choices. Each loss count uses 96 seeds. Severe losses here count a fall of at least 0.025 relative to the control. The tail averages the five smallest changes. The [paired matrix](../../../../measurements/samples.md) (`pairs.tsv`) includes the panel means and all descriptive contrasts.

| Task | Steps | Control | Change | Adjusted Interval | Losses | Severe | Tail | Worst |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Recovery | 336 | Q* | +0.000651 | [−0.001176, 0.002478] | 40 | 0 | −0.01735 | −0.02316 |
| Recovery | 336 | D* | +0.000037 | [−0.000992, 0.001065] | 33 | 0 | −0.00874 | −0.01179 |
| Recovery | 672 | Q* | +0.001655 | [−0.000485, 0.003795] | 42 | 0 | −0.01184 | −0.01561 |
| Recovery | 672 | D* | −0.000092 | [−0.001256, 0.001073] | 36 | 1 | −0.01023 | −0.02698 |
| Throughput | 336 | Q* | +0.000098 | [−0.002608, 0.002804] | 49 | 2 | −0.02431 | −0.04872 |
| Throughput | 336 | D* | +0.000243 | [−0.002667, 0.003153] | 47 | 2 | −0.02596 | −0.04609 |
| Throughput | 672 | Q* | +0.000393 | [−0.002276, 0.003063] | 46 | 1 | −0.02222 | −0.05192 |
| Throughput | 672 | D* | +0.000537 | [−0.002289, 0.003362] | 51 | 1 | −0.01762 | −0.02684 |

Throughput panel A, offset 26, returned −0.058025 with M* at step 672. Q* returned −0.006108 and D* returned −0.031186. This single fit produced both severe comparisons at that stop. The stops and controls share observations. Counts across rows cannot be added to obtain a count of independent failures.

Holding the period at 14 and using uniform averages reverses the apparent advantage over D on Throughput. M trails D by 0.000905 and 0.001003. With final weights, these differences become −0.000766 and +0.000662. The H14 uniform DQN control reaches −0.006997 at step 672, exceeding all three tuned neural means on that cell. The descriptive controls expose sensitivity to tuning on observed states.

P trails M* by 0.014640 and 0.017677 on Throughput. On Recovery at 336 steps, P leads by 0.000362. The mean hides 21 severe losses for M* against P. Recovery panel A, offset 31, returned 0.873649 with M* and 0.976880 with P.

### Different Dynamics

At the training coordinates with fresh seeds and the original law, M* minus D* ranges from −0.001067 to +0.002651. Changing only the outcome probability to 0.15 + 0.70p gives a range from −0.000178 to +0.001937. Change the dynamics on hidden coordinates and all four differences against D* are positive, from +0.000489 to +0.001308. Yet P leads M* in all four of these cells by 0.002037 to 0.005420. The shifted evaluations reuse each policy, so they provide no additional independent evidence. No method saw the shifted law during tuning.

## What Changed

Apply the [discrete target operator](protocol.md#question) to the current Burn CPU learner. Read only the 20 live successors per batch from frozen snapshots. Compute labels on the host and train through `Dqn::update_returns`. The Huber loss, Adam, and target copies stay on their normal path. We tested the operator in two related small tasks with sparse action coverage. A common network can extrapolate across coordinates, conditions, and stages. The hidden interval has no labels at training or selection. We cannot infer comparable behavior for dense replay, other task families, or online exploration.

The [development grid](../../../../measurements/samples.md) (`development.tsv`) used 32 independent seeds per task. Each rule had the same ten choices. Every target rule selected the uniform average with one deployed network. The [choices](../../../../measurements/samples.md) (`selected.tsv`) were shared by both stops. For Recovery, Q selected H1, D and M selected H28, and P selected local interpolation. For Throughput, Q selected H1, D selected H28, M selected H100, and P selected the quadratic fit. H100 is the library's default copy period. Here the learning rate and discount are 0.004 and 0.95. The default training configuration uses 0.001 and 0.99.

All rules share S1 because their two score vectors coincide at each query. `L` and `U` indicate the last online model and a uniform average of nine online models. A star marks development selection. Training order rotates within each task. The late stop includes the first 336 updates. A period of 100 leaves 36 and 72 updates since the last copy at the two stops. H1, H14, and H28 end on copy dates. Comparing the selected methods includes this difference in timing. Matched H14 contrasts hold it fixed.

## Work and Verification

The 260 tapes contain 5,241,600 transitions. Balanced development evaluation adds 3,870,720 independent observations shared across candidates. Across 64 development tapes and two stops, 26 distinct neural readouts and three planners cost 111,360 state evaluations for selection. A separate validation panel uses two seeds per task only for checks. Both blind panels contain 48 seeds per task.

| Stage | Tapes | Fits | Updates | Current Rows | Frozen Rows | Extra Online Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 64 | 832 | 559,104 | 16,773,120 | 11,182,080 | 6,881,280 |
| Validation | 4 | 24 | 16,128 | 483,840 | 322,560 | 215,040 |
| Both tests | 192 | 1,152 | 774,144 | 23,224,320 | 15,482,880 | 10,321,920 |
| Total | 260 | 2,008 | 1,349,376 | 40,481,280 | 26,987,520 | 17,418,240 |

At T = 672, one selected fit uses 672 updates, 20,160 training rows, and 13,440 frozen successor rows. D* and M* add 13,440 online successor rows. Q* copies 672 times. D* copies 24 times. M* copies 24 times on Recovery and six times on Throughput. Across the whole experiment the learner performed 243,996 scheduled hard copies. These counts exclude initialization and a synthetic preflight of three fits per panel. All methods deploy one model with three scores per query.

Each uniform average requires a running sum of 227 doubles (1,816 bytes) and a temporary export. Measuring both stops together takes 15 unique exports per fit because three dates coincide. We kept two running sums. The 30,120 exports and 683,328 neural scoring rows cover both readouts and stops. The three planners used 157,392 scoring rows. These totals count distinct fitted candidates and exclude offline replay checks.

The [training clocks](../../../../measurements/samples.md) (`training.tsv`) give means in nanoseconds. At 672 updates the test fits averaged 240.39 ms of training for Q*, 258.97 ms for D*, and 259.82 ms for M*. That component includes explicit label construction. These are elapsed times for the common host implementation. An integrated backend can use different kernels. At fixed H14 the corresponding means were 236.66, 255.65, and 259.56 ms. Initialization and the combined reads and additions cost under 0.4 ms each on average per selected treatment. The last and uniform columns each include two model imports and two batched queries of 126 states at the long stop. They accumulate both measurements and always use last before uniform.

The [shared clocks](../../../../measurements/samples.md) (`shared.tsv`) separate tape preparation, counting, completion, planning, and inference. Only sampling and counting accumulate through each stop. For the test panels at 672 updates, shared tape preparation averaged 10.14 to 11.61 ms across task and panel means. Counting plus the chosen planner's required components and current 126 queries took 0.44 to 0.68 ms. Local needs completion and solution. Quadratic adds regression. Pooled uses only pooling and its own solution. None needs neural training.

Development and validation ran locally on three workers, taking 20.86 and 1.19 seconds. On the private host with four CPU workers the two test panels took 37.51 and 37.02 seconds, using 286.55 child CPU seconds together. Panel clocks include process launches and compression. They exclude preflight, provisioning, transfers, and subsequent verification. Shared hosts introduce noise. No timing significance test was planned.

### Checks

The CPU preflight compares explicit targets with `Dqn::targets` for Q and D and checks exact agreement of the three operators at H1. The reader reconstructs every replay observation and planner action. Offset one per task and panel retains 62 weight paths and the first live successor on 14 selected updates per path. Q and S supply only frozen scores and repeat them in the online slot. For D and M the reader checks the two sets of scores at copy boundaries and reconstructs the labels. It computes both deployed forecasts from retained weights. Different summation orders yield [maximum score errors](../../../../measurements/samples.md) (`witnesses.tsv`) below 0.000001. The witness check permits a different winner only within twice the measured score error. All reported actions use the recorded single-precision scores with ties resolved in legal order.

The reader checks each reported return with both forward propagation and backward induction. A separate calculation from raw scores and laws also verified the 304 policy rows for mean return, regret, shortfall, and absolute misses and all 112 pairs for mean change, tail, minimum, and loss counts. It used no training code. These checks cover arithmetic and recorded policy decisions. Reproducing every update requires retraining.

## Reproduction

The measurement group is `compute-minto`. Run `scripts/test/compute minto` for the integrated check. From this directory, `python3 -BS test_minimum.py` exercises the arithmetic and gates offline without any observation files. Use `python3 -BS measure.py --records "$records"` to verify an extracted original archive. Missing or modified input fails the check.

For independent training, start at the repository root with the [measured Rust inputs](rust.sha256), [study sources](source.sha256), Rust 1.101.0, and cached Cargo dependencies. The [seed commitments](seeds.sha256) open from the four small files beside this document. Original records are unnecessary.

```sh
set -eu
g=crates/bench/compare/compute/history/minimum
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/minimum-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=3 CARGO_NET_OFFLINE=true
python3 -BS "$g/build.py" "$w/build" --lint
python3 -BS "$g/measure.py" --build "$w/build" --records "$w/records" --workers 3
python3 -BS "$g/measure.py" --records "$w/records" --retrained
```

Both Python 3.11 and 3.15 verified the original records. Fresh runs must reproduce the canonical [observations](observations.sha256), development choices, and non-timing summaries. Binary hashes, encoded archive bytes, and clocks can differ. The original x86-64 builds used the default CPU backend. Different floating-point reductions can fail the strict check.
