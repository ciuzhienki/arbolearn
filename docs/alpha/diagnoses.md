# What Each Negative Result Rules Out

These decisions apply the [research stages](research.md). They preserve the original tests and their stopping rules. A stage names the question currently worth answering. Each decision names a method, an operating condition, and a reason to reconsider it.

## Generation and Recursive Improvement

**Retire decreasing descendant penalties as a rescue for the fixed 70-transition trees. Continue the architecture at the mechanism stage.** On [two short deterministic tasks](../../crates/bench/compare/compute/parallel/arena/README.md), the same development panel chose Flat over twelve other controls. Seven comparisons with the selected control lost on validation. All planners had the same model access and prediction count. Flat could spend every transition on a full continuation. It used the prior and discarded the supplied values. At 390 transitions, 54.4% of the default's transitions left an absorbing state. Even perfect choices would gain only 0.00403 over Flat on that panel, below the 0.005 requirement. More seeds alone cannot fix the missing opportunity on those inputs.

The [fixed-tree calculation](../../crates/bench/compare/compute/parallel/envelope/README.md) grants a separate favorable temperature at every internal decision. Even its optimistic lower bound on total regret is 5,730 units against 3,966 for Flat. This bound keeps the root, prediction votes, and support fixed. No tuning or significance test can make that specific family win on this panel. Allowing both larger penalties and different votes lowers the bound to 1,238. Finding a single usable rule remains open. The [paper and implementation comparison](../design/details/recursive-search.md) also distinguishes the original game setting from our extensions.

A new generator, a different support, or an expensive shared evaluator changes the question. Require a small exact example, shared inputs across improvement rules, and a comparison against the best full-trajectory control with the same caching opportunities. The [suffix proof](../../crates/bench/compare/compute/parallel/splice/README.md) rules out one strict trigger on terminal rewards. Earlier rewards can create a gain from recombination.

## Particles and Rare Outcomes

**Retire the claim that root survival suffices. Continue corrected proposals at mathematical feasibility.** In a [two-stage simulator](../../crates/bench/compare/compute/parallel/particles/README.md) the protected roots survived while some warning histories vanished entirely. A fixed warning quota supplied an informative control. It could address a known intermediate signal. A simulator without access to that prefix may pay a different price. One example suffices to refute sufficiency. It gives no general estimate of the frequency of this failure.

A reservation rule has little room for tuning and covers only one part of [particle planning](../design/details/particle-planning.md). The [two-stage sampling reference](../../crates/bench/compare/compute/parallel/twice/README.md) also separates proposals and policy readout. Reassess on longer horizons with noisy observable evidence, correct the proposal probabilities, and retain a test with the signal reversed. Charge every sampled transition and report both the risk estimate and the realized decision. Effective sample size and surviving ancestors answer different questions.

## Asynchronous Inference

**Correct and retest the single-core inference. Continue engineering under a stated CPU allowance.** The [original queue](../../crates/bench/compare/compute/parallel/resident/README.md) lost to per-wave replay in all four cells. Both used one executable and the same network. Restricting the launcher to one logical CPU also restricted the resources available to the runtime. This is a real deployment condition. It was insufficient evidence about a second core.

The [paired follow-up](../../crates/bench/compare/compute/parallel/affinity/README.md) changed the affinity mask and balanced input order. The queue got faster in every pair while per-wave replay changed little. Total CPU seconds increased. Both 32-root speed medians sit close to the 10% boundary. A single host and four distinct batches provide little evidence on portability. The original host control also used a different submission path. Compare host and GPU trees sharing the same inference graph, where terminal states can leave lanes idle. Reconsider the scheduling advice if the gain disappears at matched CPU resources or if a changed output matters.

## Backups and Readout

**Defer a general greedy backup. Continue mechanism work.** The [paired blind comparison](../../crates/bench/compare/compute/width/backups/README.md) used the same search configuration with a different backup and included tuned controls. Normalized gains averaged 2.27 points. Removing Dots and Boxes gives −0.11. The intervals on the other three families include zero. A strong prior sometimes beat both searches with no visits.

The [readout experiment](../../crates/bench/compare/compute/width/cut/README.md) also found losses from discarding winning moves. Moving a backup earlier cannot recover evidence that was never sampled. A new test should separate generation, propagation, and final choice, include direct prediction, and establish a useful effect outside the favorable game. A search tree with biased leaf values may need a different estimator. The blind results remain evidence on those four families only.

## Learning from History

**Defer a universal running average. Continue single-model inference.** Two [online averages](../../crates/bench/compare/compute/history/triangle/README.md) improved late Throughput against a previously selected fixed window. Including earlier stops and severe losses removed the case for general adoption. This was a development screen. It cannot resolve rare losses under new dynamics. A fixed window chosen on independent data is a stronger control than the last model. A multi-model prediction must pay for every forward pass.

Keep optimizer state, target parameters, and the inference average independent. Reopen promotion with a cheap rule that works at unannounced stops under an unseen training process. Checkpoint alignment and prediction error are diagnostics. A reduction in either can leave every action unchanged.

**Defer replacing search with a fixed teacher. Continue learned improvement.** The [distillation study](../../crates/bench/compare/compute/parallel/distill/README.md) used a particular teacher and behavior distribution. Students can learn its mistakes. Early failures do not test a learned bound that can only remove provably inferior decisions. For that claim, compare certificates and time to a decision under the same observation access. Count feature construction, training, and the cost of producing the certificate. Reject a certificate on one counterexample even when the learning mechanism remains promising.

## Repeated Roots

**Continue fixed application reuse. Defer the large-table optimization.** The [two-host test](../../crates/bench/compare/compute/parallel/runs/README.md) checked 104 paired fingerprints. Across the timed calls per host, the candidate reduced physical visits from 13,570,944 to 8,946,496. This is a real reduction in work. It does not give the cost of retaining and returning a result.

On AArch64 the four warm cases qualified, including 64 identical roots at 0.096 and 0.097 times baseline. The cold teacher changed direction when the starting order changed on both hosts. On x86-64 only one of 13 cases passed all stability controls. Of 52 individual controls, 21 failed. The [independent audit](../../crates/bench/compare/compute/parallel/runs/README.md#independent-check-of-the-clocks) found 76 of 416 same-source ratios outside the band on x86-64 against one on AArch64. An unusually long interval on the slower side could account for the excess in 56 of the 76 cases.

The sum of elapsed intervals exceeded available process CPU time by at least 210.59 ms on x86-64. Restricting the sum to calls before disposal gave no positive lower bound. The logs cannot identify the delayed calls or separate waiting from all scheduling effects. The machines also differed in priority and host load. The 52 controls share timing processes, so the marginal counts cannot estimate a joint false rejection probability. Retain the original safety failures. Reopen the library change only with link order crossed independently against first use, paired CPU and elapsed clocks, and comparable priority.

The [application control](../../crates/bench/compare/compute/parallel/labels/README.md) instead uses knowledge that the same deterministic teacher serves every wave. It saves work across calls. A general backend cannot assume that invariant.

## Training Batches

**Continue the existing prepared API for repeated fixed input. Leave both example call sites unchanged.** A local supplement compared repeated indexed updates with one prepared batch and the same number of updates. No decision in this section changes a frozen threshold.

| Workload | Prepared / Indexed in AB | Prepared / Indexed in BA | Winning Blocks |
| --- | ---: | ---: | ---: |
| Distillation (11 rows, 160 updates) | 0.9886 | 0.9977 | 5 of 8 |
| Take-away (14 rows, 100 updates) | 0.9922 | 1.0080 | 4 of 8 |
| Synthetic (512 rows, 8 updates) | 0.7295 | 0.7408 | 8 of 8 |

**Correctness.** In the two examples the measured losses, parameter snapshots, and predictions agreed by bits on the tested CPU. The synthetic worker checked all losses and 5,251 final parameters during collection. The archive retains one set of losses and the count, so an independent offline reader cannot compare every synthetic parameter. The check does not cover optimizer internals, recovery, or other backends.

**Performance.** Neither example passed the order and block requirements. The larger batch with 256 input features and 65 actions passed both speed requirements. Its median block ratio was 0.7381. Eight blocks within a warmed process establish a local signal. The available memory samples cannot establish the registered percentile limit.

**Explanation.** Standalone preparation took 9.2494% of the indexed path by the registered paired measure. The required 10% attribution threshold failed. Standalone preparation and release need not incur the same costs as encoding during learning. The difference in training time therefore remains partly unexplained. Retain the measured benefit at this size and the original decision to defer expansion. To revisit it, measure allocation and lifetime inside matched updates and include a changing batch.

The separate local supplement `prepared.tar.gz` has SHA-256 `ea71377801ea0dcce1f4d647e937853d9d0137b65f6d0f467c899078d20d638e`. From its extraction directory, `python3 -IBS prepared/verify.py` rebuilds both summaries without a training run. Compiled libraries and workers have recorded digests only. This diagnostic is outside the registered timing groups.
