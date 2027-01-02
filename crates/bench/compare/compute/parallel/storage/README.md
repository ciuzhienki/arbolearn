# Comparing Random Inputs in Storage Dispatch

**With fixed feedback, equal allocation on shared scenarios reduced first-action regret against T16 on independent inputs.** T16 on shared inputs (Twin) had lower development regret than Shared in three cells and never entered validation. Keep these methods experimental.

## Findings

On 32 development blocks Shared pairs missed all primary screens. Point estimates placed it 0.59 to 2.29 behind the selected control. Against Shared alone, adding complements changed regret by +0.63, +2.29, +0.51, and −0.20 in table order. Omitting block 22 reverses the second difference to −0.05. This diagnostic changes no decision. These estimates cannot establish harm.

The separate comparison of flat sharing selected Shared at both widths. Its [candidate list](protocol.md) excluded Twin and Array. Twin won the primary control selection except at width eight with scrambled inputs. In Twin, an earlier draw in another slot can reveal information about the next evaluation. A comparison against Twin needs fresh validation.

Validation used new random inputs across all 2,048 initial states. All 32 states seen in development recur. For the validated methods, a fixed permutation preserves the joint sampling law. Layouts reuse keys within a block and give dependent observations of the same two budgets. Use the [repetition weights](inference.md) to give each state equal influence. Average the two shock rates. The table shows mean regret and simultaneous intervals for its reduction. Each row passed both secondary contrasts and the practical screens on point estimates. The first row repeats one contrast.

| Width | Layout | Shared | T16 | Gain over T16 | Selected Control | Gain over Control |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | Ordered | 3.75 | 7.55 | 3.81 [3.06, 4.59] | T16 | 3.81 [3.06, 4.59] |
| 8 | Scrambled | 3.75 | 7.39 | 3.64 [2.88, 4.43] | UCT 128 | 4.51 [3.69, 5.38] |
| 32 | Ordered | 1.66 | 5.81 | 4.16 [3.59, 4.76] | Independent | 4.88 [4.26, 5.54] |
| 32 | Scrambled | 1.65 | 5.87 | 4.22 [3.65, 4.82] | UCT 128 | 4.51 [3.93, 5.13] |

Independent held the allocation fixed while changing the inputs across arms. Its regret ranged from 6.53 to 8.40. Only one comparison with Independent was a selected validation contrast. Sharing lets favorable and adverse scenarios affect competing actions together. The variance of a cost difference subtracts twice the covariance. The effect can reverse when that covariance is negative. Smaller variance alone does not guarantee smaller regret.

**Risk remains.** Raw severe changes relative to T16 count all 16,946 decisions per cell. A positive shortfall change means higher risk for Shared. The last four columns separate low and high shock rates.

| Width | Layout | Losses | Gains | Low Gain | High Gain | Low Shortfall | High Shortfall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | Ordered | 376 | 463 | 2.10 | 5.51 | +0.00316 | −0.00219 |
| 8 | Scrambled | 339 | 490 | 2.39 | 4.88 | +0.00279 | −0.00250 |
| 32 | Ordered | 8 | 180 | 3.03 | 5.28 | −0.00028 | −0.00331 |
| 32 | Scrambled | 5 | 178 | 3.07 | 5.37 | −0.00014 | −0.00345 |

Mean tail deficit increased against T16 at both rates in every cell. At width eight with ordered inputs, the low rate produced 1.58% absolute severe regret for Shared against 0.89% for T16. On block 7,143 the start was hour 18, charge 6, previous output 2, and weather zero. Shared chose 2 against T16's 3. This added 218.63 expected cost units and 50.06 percentage points in shortfall probability. At the high rate the same block lost 217.74. The fixed continuation limits hourly changes to one. With optimal recourse the absolute regrets for 2 fall to 1.76 and 2.25. Scrambled inputs also produced losses above 170 in at least two of 12 repetitions at state `(18, 3, 4, 0)`.

Optimizing all steps reduced the mean exact costs by 79.65 and 109.09 units, much more than the gains from changing the first decision. The two policies had a common optimal first action in only 811 and 818 of 2,048 states. Under optimal recourse Shared had lower mean regret than T16 in each cell. This is descriptive. The planner lacks that probability model.

## Scope

The [protocol](protocol.md) compares how planners sample uncertainty when choosing an initial output from eight actions. A fixed policy handles the next 23 hours. One simulation costs 24 transitions. Each search buys 64 or 256 simulations. Direct feedback uses no simulation. All searches visit every action, so differences in quality concern the decision within that menu.

The lookup tables use the cost unit in the [decision screens](inference.md). Lower regret is better. Positive paired gain favors the named method. Only the selected control is the reference for a given contrast. The sample order within a block shuffles action indices before tie resolution. The library methods retain their native tie handling. The only simulation interface available to a planner takes a state, an action, and two uniform tickets. The Rust process receives no optimal values.

## Tables

- [Outcomes](../../../../measurements/samples.md) (`outcomes.tsv`) include expected cost, regret, mean rank with ties, exact hit counts, absolute severe counts, worst regret, and risks. The alternative regret allows optimal control after the first action.
- [Contrasts](../../../../measurements/samples.md) (`screen.tsv`) use paired changes in expected cost. Percentiles use the lower order statistic of root means. Validation `se` includes variation across states and does not enter the confidence bound. The loss and win counts use individual decisions. The block columns flag either rate and use inverse repetition weights. Decision counts are raw. See [worst paired cases](../../../../measurements/samples.md) (`cases.tsv`) by rate.
- [Exposure](../../../../measurements/samples.md) (`exposure.tsv`) counts decisions with a simulated spike at the first step, only later, or never. Shared counts one spike eight times in the work table. At width eight with ordered inputs, 125,584 such visits represent 15,698 events. At the lower rate Shared saw no spike in 5,839 of 8,473 decisions against 405 for Independent. These groups cannot isolate a causal effect.
- [Recourse](../../../../measurements/samples.md) (`recourse.tsv`) compares the best first action under the same feedback with the best possible policy. Agreement means that at least one first action is optimal for both policies.
- [Search work](../../../../measurements/samples.md) (`cost.tsv`) reports logical simulator calls even when two trajectories meet. Ticket words include unused draws in `XDD` and draws for shuffling strata. They exclude stream initialization, simulator setup, and allocator randomness. Timings include input generation, root allocation, and checks. They exclude the private layout setup and process communication. The direct rule has no isolated timing. [Run totals](../../../../measurements/samples.md) (`runs.tsv`) include setup, communication, and compression. Development paid for 12,779,520 steps and validation for 911,016,960. On one [HW4](../../../../measurements/hardware.md) thread, the validation collector took 45.23 seconds. Median decision times ranged from 28 to 112 microseconds for Shared, 34 to 136 for Independent, and 95 to 502 for T16. The forced chain adds library overhead. These measurements do not compare optimized implementations at fixed time. The memory column measures peak child resident memory. The original collector runs in a fresh process per panel, with one Rust child.

## Independent Checks

The [scorer](oracle.py) propagates integer numerators over a denominator of `4096²⁴`. The largest possible deficit is 22. Pack the cumulative probabilities for thresholds 0 through 21 into 289 bits each. Truncate fields below the current deficit before adding weighted successors. Each sum fits its field since total mass is at most `2²⁸⁸`. For maximum deficit M the worst 5% average is `Σₖ min(1, 20 P(M > k))`. Share transition calculations across previous outputs and add the ramp cost separately. One scoring pass evaluates 393,216 weighted branches per rate, 786,432 in total, outside the planning budget.

[Offline tests](test_storage.py) enumerate two hours of paths and optimize the second action separately. During archive review, a [second implementation](recount.py) reconstructs the first block of inputs from the keys and the visit counts. It checks all eight cost totals and event counts for each method. It does not independently choose tree visits.

## Reproduction

Use Linux, Python 3.11 or later, and Rust with the measured checkout. Run the small tests without records.

```bash
p=crates/bench/compare/compute/parallel/storage
python3 -BS "$p/test_storage.py"
```

Recompute decisions without the archive in a new directory.

```bash
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/storage-repeat.XXXXXXXX")
python3 -BS "$p/build.py" --work "$d"
python3 -BS "$p/review.py" --records "$d/replay" --repeat "$d/worker"
```

The build shares [search instrumentation](../segments/build.py) with other panels. It leaves the ordinary mean backup active. Add `--check` to the build command for Rust tests and linting. Replays compare decisions, visit counts, simulated events, integer costs, and statistical summaries. Timings and compressed bytes may change.

For full archive verification run `python3 -BS "$p/review.py" --records DIR` with the extracted record directory. It verifies exact archived hashes, costs, and timings. Missing records fail the check.
