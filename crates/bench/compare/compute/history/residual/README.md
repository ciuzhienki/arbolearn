# Correcting a Fixed Policy After Changes

**Stop at development.** The correction R changed fewer than one action per policy on average. It reduced the observed count of severe losses against the tuned fixed learner F compared with the previous adaptive learner A. It still lost 0.025182 once and gave no useful mean improvement over F or the tuned fixed correction G. Only [five of nine requirements](../../../../measurements/samples.md) (`decision.tsv`) passed. There was no blind run.

## Returns and Costs of Errors

These [paired means](../../../../measurements/samples.md) (`overall.tsv`) subtract each reference from R. S is stable, J changes all contexts at once, and L changes each at an independent time. The main comparison weights S and J equally. R gained 0.000077 over F on Reserve and lost 0.000159 on Dispatch in that mixture. G tunes the observation window and the switching threshold. G1 tunes the window while retaining R's threshold. P is a tuned empirical planner. The final three rows give fixed controls access to the regime.

| Reference | Balanced S and J | Paired Standard Error | S | J | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| F, fixed learner | −0.000041 | 0.000098 | +0.000585 | −0.000667 | −0.000745 |
| A, predictive memory | −0.000735 | 0.000187 | −0.001377 | −0.000092 | +0.000658 |
| G, fixed correction | +0.000002 | 0.000091 | +0.000571 | −0.000567 | −0.000686 |
| G1, fixed weighting | +0.000160 | 0.000075 | +0.000683 | −0.000362 | −0.000387 |
| R0, no noise threshold | +0.002828 | 0.000182 | +0.000560 | +0.005097 | +0.005202 |
| P, table | +0.003290 | 0.000357 | +0.003001 | +0.003579 | +0.004243 |
| K, informed learner | −0.001311 | 0.000176 | −0.001230 | −0.001393 | −0.000656 |
| KG, informed correction | −0.000338 | 0.000099 | −0.000106 | −0.000570 | −0.000636 |
| KP, informed table | +0.001770 | 0.000373 | +0.000667 | +0.002874 | +0.003099 |

The positive difference against G passed a sign check at +0.000002, far below its standard error of 0.000091. It gives little reason to prefer an adaptive weight. R also passed the two checks for changed environments because each allowed a loss of 0.001 against F. Its mean trailed F under **both** kinds of change. Only stability gave a positive mean against F.

The screen used 64 fresh seeds per task. Each paired return averages the exact endpoint law over all 30 starts. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) includes each return level, the optimum, and losses by condition. Both budgets and coverage levels share a seed and so do all three regimes. For each overall standard error, average conditions within a seed before combining the two independent task strata with equal weights. These are descriptive development results on familiar tasks and states. The screen cannot establish safety or generalization.

Among 1,024 dependent S and J outcomes, R declined 268 times against F and never lost at least 0.025. L contributed 184 declines and one severe loss across 512 outcomes. A had five severe outcomes against F under J and three under L, affecting four and three Dispatch seeds respectively. The [seed counts](../../../../measurements/samples.md) (`risk.tsv`) flag any severe loss over both budgets and both coverage levels within a regime. The decline in counts from A to R describes two different methods, only one of which keeps F as a fallback. R also had five severe losses against A and thirteen against P across the three regimes.

## Where the Correction Failed

The mean weight on older observations fell from 0.675 in S to 0.429 in J and 0.432 in L. R changed 0.90, 0.92, and 0.98 actions per 30 starts respectively. With two visible actions, F selected an unsupported action at about ten starts per fit. The [evidence table](../../../../measurements/samples.md) (`evidence.tsv`) reports these means by task, budget, and coverage. The threshold helped against R0 after changes. The improvement over G disappeared when stable and changing tasks were combined.

A post hoc replay of the severe loss in Dispatch, L, index 0 at 336 updates with two visible actions found four switches. All four moved to actions with negative exact advantage under F's continuation. For row 15, the context at 1/2 changed at update 289. Only 48 of 84 recent observations followed that change. The old weight was 0.717. R estimated a gain of 0.1103 from moving from action 0 to action 2, above the noise threshold of 0.0497. The exact advantage was −0.1597. Row 23 contributed another large loss at the terminal stage, where no continuation estimate was involved.

For this replay, multiply the exact advantage of each switch by the discounted visitation mass of its state under R, starting with mass 1/30 on every state. The four contributions in row order 2, 9, 15, and 23 were −0.004289, −0.001993, −0.009316, and −0.009584. Their sum gives the observed decline. A gained 0.006126 over F on this same fit. The example shows how supported switches can still compound errors.

### How Recent Is the Evidence?

At 336 updates the recent block covers updates 253 through 336. Of the 132 possible change times from 169 through 300, 47 fall after that block begins. A change at update 300 leaves 47 of the 84 observations under the old law. At 672 updates the recent block begins at 505, after all scheduled changes. The earlier block can still mix both laws.

The [switch threshold](correction.py) measures sampling variation and omits bias relative to the final law. For a fixed continuation and an old block weight of w, any bias in the old block contributes w times that bias. The recent block contributes its own bias times 1 − w. For example, suppose an advantage changes from +0.2 to −0.1 at update 289. Even with zero weight on the old block, the recent block's expected advantage is `(36 × 0.2 − 48 × 0.1) / 84`, or +0.0286. These illustrative advantages differ from the measured row above. In R, estimating the weight and continuation from the same data further complicates the error.

## Information and Computation

The [protocol](protocol.md) uses the same 30 starts as the [memory study](../retention/README.md). Each has two or three visible actions out of three legal choices. At 336 and 672 updates, R uses the trained fixed policy F and two sets of observation summaries. The first covers the older three quarters. The second covers the recent quarter. Revalue both at F's current greedy successor scores, including a discount of 0.95 when a successor exists. R pools the squared change and the estimated noise over the visible actions at each coordinate. It caps the old weight at 0.75 and lowers it as the change exceeds the estimated noise. This assumes that all six starts in the same context can inform a common weight. An isolated change could be diluted.

R stays with F whenever its chosen action lacks observations. Otherwise R can move to the highest estimated visible alternative only if its advantage exceeds one estimated standard error plus 1e−10. R0 uses zero standard errors with the same data. The score cannot tell whether an unsupported F action was already wrong. The continuation assumes F's downstream actions even when R also changes them. The fitted network, candidate choice, and estimated weight depend on the observations. A standard error here sets a threshold and has no coverage guarantee.

The earlier study had tuned F and the predictive mixture A on 128 other seeds per task. K knows which regime applies. F and K each searched eight memory rules crossed with eight readouts. The extra [control selection](../../../../measurements/samples.md) (`selected.tsv`) here used 32 new seeds per task. G searched 28 fixed corrections including F and G1 searched the nine with one standard error. P tuned nine table estimators on the same samples. It estimates rewards and successor frequencies before interpolating any missing action across ordered coordinates at the same stage and condition. It uses the nearest observed value outside that support. KG and KP have the same tuning budget with the regime known. Like K, they can lose to an uninformed choice. The optimal return with the true law is an upper bound. No deployed correction receives that law or the change schedule.

For each endpoint F already requires 30 neural predictions to supply decisions on the complete grid. R retains the 30 single precision maxima and action indices, or 150 bytes before metadata. It needs no further neural predictions on this grid. A deployment querying only one state could require additional successor calls. The two blocks need four sums per visible action for reward, its square, high successor count, and reward on high successors. This is 3,840 or 5,760 bytes in double precision per endpoint if stored densely over visible actions. The pilot instead stores all 24 blocks of 28 updates for auditing both endpoints, including zero slots for hidden actions. Each regime and coverage combination uses 69,120 bytes for the moments before compression. The correction does not feed back into training.

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) counts independent indexed transition tickets once per task and seed. Three environments reuse them with different laws. The mask removes one of the sampled actions in the two-action condition. Training inputs count every fit that uses a label. Fits sharing a memory rule within a regime and mask reuse the same training trajectory for both budgets and multiple readouts. Each fit uses 30 online predictions per update. Target caches evaluate 20 states at initialization and at each of 24 target refreshes. Reading eight models at both endpoints costs 480 predictions. The fixed choices do not need all eight readouts in isolation.

One shared x86-64 Linux machine with [HW4](../../../../measurements/hardware.md), Rust 1.101.0, and Python 3.15.3 used two training workers. The workflow took 63.69 seconds. Preparation took 1.05 seconds. Tuning collection and verification took 3.79 and 17.09 seconds. Screening collection and verification took 7.01 and 34.71 seconds. Across 4,128 fits, the worker training clocks totaled 20.20 seconds. Constructing the moment blocks took 0.20 seconds. The Python implementation of R took 1.23 seconds across 2,304 endpoints within verification. This includes recombining blocks and constructing the successor cache. R0 and fixed controls run outside that clock. Timings depend on ordering, contention, and implementation. A separate complete review of the archive took 57.63 seconds.

## Reproducibility

The [source fingerprint](source.sha256) covers the protocol, [seed commitment](commitment.sha256), training code, reader, and tests. We fixed both development roots in advance, wrote the selection digest before generating the screen, and recorded both stages' source and protocol digests. The reader reconstructs all transition draws and masks, checks the four moments per block, and evaluates each policy forward and backward. A separate calculation recovered the binary event counts from rewards and used the variance of a two-point distribution. Its corrections and threshold-free choices agreed at all 2,304 endpoints. This check depends on bounded rewards. The worker rejects observed rewards above 1.5 in absolute value.

Floating point addition can change an exact table tie. Python 3.12 introduced compensated summation of floats. With the earlier sequential sum, six tuning and eighteen screening actions changed among the nine table candidates, out of 207,360 and 414,720 actions respectively. All network and correction actions agreed. All 72 selected control indices agreed. One development mean in the selection file differed.

For example, on Reserve tuning index 3 in S with full coverage and 336 updates, the final stage of row 10 had a tie under the table with old weight 0.25. For actions 1 and 2 the old event counts were 153 and 144 out of 252. The recent counts were 58 and 45 out of 84. The 1/8 difference in weighted frequencies exactly offsets the 0.09375 difference in base reward. Sequential addition left action 2 ahead by about 10⁻¹⁷. Compensated addition gave identical scores and chose action 1. The action comparison breaks exact ties by index. The tolerance for comparing mean returns does not apply to actions.

The commands below use the [compatibility entry point](../../../../../../scripts/measurement/rounded.py). On Python 3.11 it confines `math.fsum` to the correction module. Newer Python versions use the original summation. This reproduced the worker payloads, control selection file, and summaries with Python 3.11.18. Timing bytes have a separate archive check. No frozen source or measurement was changed to handle this difference.

Use Python 3.11 or newer and Rust 1.95 or newer from the repository root. Ordinary checks need no experiment archive.

```sh
study=crates/bench/compare/compute/history/residual
(cd "$study/.." && sha256sum --quiet -c residual/source.sha256)
python3 -BS "$study/test_residual.py"
python3 -BS "$study/worker.py" --test
```

For a complete review set `records` to the directory containing the [four required files](records.sha256). The reader rejects absent, additional, or changed records.

```sh
python3 -BS scripts/measurement/rounded.py residual --records "$records"
```

For fresh training from source alone, choose an empty directory. The [deterministic payloads](payload.sha256) exclude clocks and compression.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/residual.XXXXXXXX")
python3 -BS scripts/measurement/rounded.py residual-run --workers 2 --records "$fresh"
python3 -BS scripts/measurement/rounded.py residual --fresh --records "$fresh"
```
