# Does Restricting the Target Reduce Severe Losses?

**For the chosen average K with one visible action per state and fresh labels at every update (C1), restricting the target reduced the count of severe losses against each task's reference table in both blind panels at both budgets.** None of the four paired tests passed after adjustment. The restriction introduced new severe losses on some fits and increased the size of the worst loss at 336 updates on both tasks. At two visible actions it increased harm on Throughput. We found no basis for recommending it across these conditions.

The [previous experiment](../missing/README.md) varied how many actions had labels at each observed state. Fewer actions also meant more observations for each remaining action. Here the [protocol](protocol.md) pairs the same order of actions, indexed draws, and initialization across all conditions within a fit. Each fit trains at five ordered anchors on Recovery or Throughput. We score the deployed policy by exact discounted return on 96 starts at 16 unseen points between 1/4 and 3/4. Neither training nor tuning sees those points. A fit gives one observation per comparison. Two independent blind panels each supplied 1,024 fits per task. The two budgets share training prefixes.

**All** admits every legal action when the online network selects the successor action for a Double Q target. **Seen** admits only actions in the successor state's predetermined mask, even if the first sample for that action has yet to arrive. The target network evaluates the chosen action. Every deployed policy may choose any of the three legal actions.

At budget T, each fit on path C uses T updates with 30 fresh labels each. The digit gives the number of visible actions per observed state. Paths L and R respectively stop early and replay observations, as detailed [below](#what-changes-when-fewer-actions-are-visible). K is a fixed average chosen separately for each task, budget, and number of visible actions. We [ranked seven averages](../../../../measurements/samples.md) (`development.tsv`) on independent evaluation labels at the anchors in 64 development fits per task. We [fixed the choices](../../../../measurements/samples.md) (`selected.tsv`) for C under All and carried them to Seen and replay. Another 64 fits per task checked [validation](../../../../measurements/samples.md) (`validation.tsv`) without changing those choices. U is the uniform average of nine checkpoints. F is the final model. All reported uncertainty conditions on these development choices.

## One Visible Action

The [earlier ordered results](../missing/README.md#returns-on-ordered-coordinates) determined the reference for each task in advance. We use local interpolation for Recovery and quadratic regression for Throughput. Each table gets exactly the distinct observations used by the corresponding neural fit. A severe loss means a decline of at least 0.025 in exact return.

These results use K on C1. The first two columns of changes compare Seen with All and with the reference. The intervals are adjusted paired normal intervals rounded outward. The last column counts severe losses against the reference out of 2,048 paired fits.

| Task | T | Seen Minus All [Interval] | Seen Minus Table [Interval] | Severe All → Seen |
|---|---:|---:|---:|---:|
| Recovery | 336 | +0.001654 [−0.000132, +0.003441] | +0.001504 [−0.001309, +0.004317] | 409 → 356 |
| Recovery | 672 | +0.000623 [−0.001221, +0.002467] | +0.002565 [−0.000152, +0.005282] | 367 → 332 |
| Throughput | 336 | +0.000945 [−0.001077, +0.002968] | +0.011679 [+0.008349, +0.015009] | 377 → 337 |
| Throughput | 672 | +0.000482 [−0.001536, +0.002499] | +0.014975 [+0.011697, +0.018253] | 324 → 280 |

The [paired events](../../../../measurements/samples.md) (`harm.tsv`) show substantial turnover. For example, on Recovery at 336, switching to Seen prevented 164 severe losses against the table but introduced 111. A negative panel change means fewer severe losses for Seen. The last column gives the mean change against the table over the worst 103 fits for each rule.

| Task | T | Both | Seen Only | All Only | Neither | Change A / B | Exact Probability | Worst 103 All → Seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recovery | 336 | 245 | 111 | 164 | 1,528 | −34 / −19 | 0.001665 | −0.07697 → −0.07118 |
| Recovery | 672 | 204 | 128 | 163 | 1,553 | −27 / −8 | 0.046063 | −0.07270 → −0.06800 |
| Throughput | 336 | 231 | 106 | 146 | 1,565 | −19 / −21 | 0.013859 | −0.07006 → −0.06463 |
| Throughput | 672 | 181 | 99 | 143 | 1,625 | −22 / −22 | 0.005596 | −0.06565 → −0.05973 |

The [primary test](../../../../measurements/samples.md) (`rescue.tsv`) required p below 0.01 / 128. Only Recovery at 336 cleared the mean floor of −0.0005 against All. Only Throughput cleared the mean gain criterion against the strong table. Upper severe loss limits against that table ranged from 16.95% to 20.96% for Seen. Its worst individual decline grew at 336 on both tasks. On Recovery it reached 0.11958 at fit 917 in panel A, up from 0.11585 for All. On Throughput it reached 0.10620 at fit 212 in panel A, up from 0.10126. Comparing Seen directly with All also found 131 to 216 severe declines per setting.

### Are the Gains Reliable?

- **Other tables.** Seen with K beat local, quadratic, and pooled in all 12 C1 sample means. Nine adjusted lower limits exceeded 0.0005. All with K had 11 positive means. On Recovery at 336 it trailed local by 0.000150, with panel changes of −0.001101 and +0.000801. The advantage over all three tables in the earlier experiment did not repeat consistently. None of the 108 K comparisons with tables met the full gain rule.
- **Other averages.** For U, restricting the target reduced severe losses against local on Recovery at 336 on C1 and R1. The paired counts of new versus prevented losses were 90 versus 160 and 111 versus 190. Both passed the adjusted harm test. On C1 the mean change against local was +0.001265 with interval [−0.001556, +0.004085] and 353 severe losses. For F, none of the paired harm reductions passed. K beat F on the mean criterion in all 36 settings, but only the two full coverage comparisons at 672 passed the risk test.
- **Development uncertainty.** K uses the winner under All on path C. The [policy means](../../../../measurements/samples.md) (`matrix.tsv`) also show `tuned`, chosen separately within each condition on the same development fits. The choices matched in three of eight C conditions under Seen and none of 16 replay conditions. On replay, retuning raised the blind mean eight times and lowered it eight times. On C1 at 672 on Recovery it changed Seen minus All from +0.000623 to −0.000376. These descriptive changes leave the value of retuning uncertain.

## Two or Three Visible Actions

On Throughput at C2, switching K to Seen raised severe losses against quadratic from 314 to 396 at 336 and from 211 to 280 at 672. The paired increases passed the adjusted harm test. The mean changes against All were −0.002091 [−0.002797, −0.001385] and −0.001991 [−0.002692, −0.001290]. The reverse risk criterion prevented a joint gain claim for All. Across C2 and R2 for K, U, and F, harm rose significantly in 11 of 12 Throughput comparisons. Removing the two repeats where K equals U at 672 leaves nine increases among ten distinct paired comparisons. These share fits. The remaining comparison was F on R2 at 672. On Recovery at C2, K gained 0.000633 and 0.000552 in mean under Seen. Both lower limits fell below 0.0005.

The [target counts](../../../../measurements/samples.md) (`targets.tsv`) measure how often the restriction would change the selected action. They give no estimate of the size of the change in target value. Under All, the unrestricted winner fell outside the successor mask on 63.4% to 68.7% of C1 backups and 32.2% to 34.9% on C2. Under Seen the diagnostic checks the unrestricted winner along its own trajectory. These counts exclude terminal labels. With three visible actions every backup agreed, so C3 has a single entry under All. The [worker test](worker.rs) matched every update of All to the prior learner over 672 steps at each mask. With full coverage it also matched the learner states for Seen and All. K trailed local and quadratic in all eight C3 means. Seven met the joint loss rule.

## What Changes When Fewer Actions Are Visible?

The schedule comparison uses All and a common average W over the four latest target copies, at ages 84, 56, 28, and 0 updates. L stops when each visible action at each state has T/3 samples, matching full coverage. R starts from that same fit and replays those labels to reach T updates. C instead continues on fresh observations. At full coverage the three paths coincide at C3.

The table gives paired mean changes followed by severe decline counts. The first three means sum to the last, up to rounding. Event counts do not add. R minus C3 matches both the sample count per visible action and the number of updates.

| Task | T | Visible | L Minus C3 | R Minus L | C Minus R | R Minus C3 | C Minus C3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recovery | 336 | 1 | −0.029202 / 964 | +0.003385 / 222 | +0.000410 / 83 | −0.025817 / 862 | −0.025407 / 828 |
| Recovery | 672 | 1 | −0.029836 / 950 | +0.004406 / 71 | +0.000190 / 94 | −0.025429 / 842 | −0.025239 / 833 |
| Throughput | 336 | 1 | −0.041815 / 1,371 | +0.013707 / 99 | +0.000247 / 97 | −0.028108 / 936 | −0.027861 / 938 |
| Throughput | 672 | 1 | −0.035165 / 1,121 | +0.005492 / 61 | +0.000367 / 95 | −0.029673 / 963 | −0.029306 / 954 |
| Recovery | 336 | 2 | −0.008031 / 233 | +0.002808 / 27 | +0.000334 / 59 | −0.005223 / 146 | −0.004889 / 166 |
| Recovery | 672 | 2 | −0.005997 / 139 | +0.001149 / 23 | +0.000236 / 41 | −0.004848 / 120 | −0.004611 / 125 |
| Throughput | 336 | 2 | −0.009876 / 270 | +0.004241 / 19 | +0.000172 / 42 | −0.005635 / 155 | −0.005464 / 180 |
| Throughput | 672 | 2 | −0.008708 / 190 | +0.001879 / 21 | +0.000524 / 36 | −0.006829 / 147 | −0.006305 / 143 |

**Repeated updates.** R1 uses every label three times. R2 repeats half its labels once. It repeated the second half on 1,013 Recovery and 1,023 Throughput fits out of 2,048 each. Each R2 fit still gives one half twice the weight of the other. R minus L adds optimizer steps and target refreshes. R minus C3 changes both coverage and reuse.

Seven of the eight W intervals for R minus L cleared the mean floor. None passed the absolute risk criterion. L and R share exactly the same reference table. Relative to that table, R reduced severe losses in six of eight paired tests for W and four of eight for F after adjustment. These relative reductions do not establish a risk below 1%.

**Fresh observations.** C minus R changes both precision and dependence between updates. All 16 mean intervals across W and F included zero. One paired harm test passed. On Throughput at 336, C2 with W introduced 178 severe losses and avoided 102 against R2 with W when each used its own quadratic reference (p = 0.00000654). Comparing both against the same full coverage reference gave 166 new and 164 avoided (descriptive p = 0.956). The reference itself improved by 0.002048. The change in relative harm depends on which reference we use.

At one action, tripling the number of fresh observations from R1 to C1 left all four reference mean comparisons open. At two actions, local improved on Recovery by 0.002219 at 336 and 0.001469 at 672. Both passed the joint gain rule. Quadratic improved on Throughput by 0.002048 and 0.001319. Both cleared the mean criterion but had nine severe losses each.

**Full coverage.** At one action the reference under R lost 0.02991 to 0.05237 against its full coverage counterpart. All four comparisons met the joint loss rule. The corresponding W loss in mean was smaller in every setting. This helps explain how a neural policy could improve relative to a table while its own return fell. On Throughput at 336, F lost 0.022953 on average under R1 against C3. The quadratic reference lost 0.049413. Against each path's own table we counted 279 new and 403 avoided severe losses for R1. Scoring both against the full coverage table reversed the direction, with 899 new and 149 avoided. The latter comparison belongs to the 80 descriptive checks with a fixed reference.

## How to Read the Evidence

The [registered contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) use family error 5% split between 360 approximate paired normal intervals (2%), 720 exact one-sided binomial limits (2%), and 128 two-sided exact McNemar tests (1%). The adjustment keeps the repeats where K equals U. Removing them leaves 345 distinct contrasts and 124 distinct paired harm tests. These comparisons share fits and are dependent. A useful gain requires both panel means above zero, an adjusted lower mean limit above 0.0005, and a severe loss risk limit below 1%. At most four severe losses in 2,048 fits can pass the risk criterion. The reverse comparison uses the same thresholds. In the contrast table, `forward_risk` and `reverse_risk` flag a mean advantage for the first or second method, respectively, that failed the corresponding severe loss criterion. Parity requires the mean interval within ±0.0005 and both risk limits below 1%. A constant difference cannot establish parity from the normal calculation.

These mean intervals have no finite sample guarantee. [Task bounds](effects.py) from the best and worst policies give Hoeffding half widths of 0.02044 for Recovery and 0.01539 for Throughput. The conservative intervals in `bound_low` and `bound_high` include zero for 304 of 360 comparisons, including all four gains under the normal analysis. Tail risk also has limited resolution. A true risk of 0.1% still gives a 13% chance of seeing no cases across 2,048 fits. Even a unanimous paired change needs at least 15 discordant fits to pass the adjusted McNemar test. The [minima and averages over the worst 103 fits](../../../../measurements/samples.md) (`cases.tsv`) describe this sample. The worst 103 may be different fits for different comparisons.

## Costs and Checks

The [standalone costs](../../../../measurements/samples.md) (`costs.tsv`) count one policy at one budget. For K and `tuned` they exclude the shared development work reported below. C needs 10,080 or 20,160 draws. R and L use one third of that at one visible action and two thirds at two. All three paths use 30 online predictions and 20 successor selections per update. The target cache needs 20 predictions initially and after every 28 updates. F needs no running average. K and U each process nine snapshots. W stores a ring of four copies and averages them once. No policy needs more than one neural prediction at deployment.

One model contains 227 double precision weights, or 1,816 bytes. The fit for F uses 8,014 bytes for model arrays, Adam moments, the target cache, and successor masks. K and U need another 1,816 bytes each in separate runs. W adds 9,080 bytes for the ring and its result. The R buffer adds 241,920 to 967,680 bytes at 2,160 per batch in this layout. These are array sizes. They omit temporary gradients, activations, counters, audit copies, and allocator overhead. Local and quadratic planning use 90 backups. Pooled planning uses 18. Their policies for the unseen region need 288, 432, and 144 bytes respectively.

The [collection](../../../../measurements/samples.md) (`panels.tsv`) shares 1,232 batches of 30 distinct draws per fit across five trajectories and eight replay branches. It stores 2,661,120 bytes of batches per active fit. Each fit costs 5,376 updates including replay. The 128 development fits consumed 4,730,880 training draws and 688,128 updates. Evaluating all candidates on independent anchor labels added 7,741,440 observations. K and the separately tuned choices rely on this development work. U, W, F, and each individual table need none. Validation used another 128 fits with the same training workload and no new evaluation labels. The two blind panels used 151,388,160 training draws and 22,020,096 updates. Two separate debugging fits used 73,920 draws and 10,752 updates. Neither predicted in the gap.

We collected on the shared machine [HW4](../../../../measurements/hardware.md) running x86-64 Linux with Rust 1.101.0 and Python 3.15.3. The [build helper](build.py) inserts the successor action lookup into an in-memory copy of the [learner](../learn.rs) and imports the [masked loss](../missing/worker.rs), [sampler](../missing/sampling.rs), and [planner](../missing/planning.rs). It compiles with Rust edition 2024, optimization level 3, and one code generation unit. Two local workers return fits in seed order. Panels run sequentially. Development and validation took 3.27 and 3.29 seconds. Checking development and locking the choices added 2.35 seconds. Checking validation added 1.50 seconds. Panels A and B took 57.93 and 63.77 seconds. These figures exclude compilation and offline review.

For path C, mean sampling costs ranged from 0.51 to 1.16 milliseconds. Fitting took 2.95 to 6.59 milliseconds, including checks of both target choices. Maintaining K added 2.33 to 8.13 microseconds. Table construction took 66 to 176 microseconds and planning took another 0.10 to 1.09. A deployed K prediction averaged 96 to 108 nanoseconds per state over batches of 96, including tie checks. Table decisions took about 5 to 10. The worker rotates prediction order within each method family. Timings include contention, timer overhead, and shared prefixes. They exclude serialization. Adding these component clocks cannot establish an end-to-end speedup.

Reviewing a separate backup and an isolated source rerun took about 98 to 101 seconds each. Rebuilding with Python 3.12.12 matched all four numerical payloads, the development choices, and every deterministic summary. Checking the original records against the published summaries took 101.70 seconds. Rechecking the fresh run took 110.18 seconds. A separate calculation on the backup read the actions directly, applied the two transition laws, and verified aggregate means over 557,056 policy returns, all 360 paired summaries, all 720 risk limits, and all 208 paired event tables. These checks add no statistical observations.

## Reproduce

Use Python 3.11 or newer with the standard library and Rust 1.91 or newer. The ordinary checks need no measurement archive or network. Start at the repository root.

```sh
study=crates/bench/compare/compute/history/coverage
(cd "$study/.." && sha256sum --quiet -c coverage/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_coverage.py"
python3 -BS "$study/build.py" --test
```

For the [full review](audit_coverage.py), set `records` to the directory containing the [ten archived files](records.sha256). Unexpected, missing, or altered records fail the check.

```sh
python3 -BS "$study/audit_coverage.py" --records "$records"
```

The [reader](coverage_data.py) reconstructs masks and counts using the [earlier counter](../missing/count.rs) and checks every table and recorded schedule. For the first fit of each task and panel it rebuilds every candidate from double precision snapshots, rounds scores to single precision, and checks the resulting actions. The other fits store neural actions and tie counts. The [scoring code](effects.py) compares backward induction with forward propagation of occupancy. Only retraining repeats the optimizer updates.

To repeat the experiment from scratch, use a new directory. The fresh review checks all [uncompressed payloads](../../../../measurements/samples.md) (`payload.tsv`) and deterministic summaries. Times and compression can change.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/coverage.XXXXXXXX")
python3 -BS "$study/collect_coverage.py" --records "$work/records"
python3 -BS "$study/audit_coverage.py" --records "$work/records" --fresh
```

A failed worker can leave a prefix without final metadata. The [collector](collect_coverage.py) may omit records from concurrent jobs when it stops. Preserve any partial files. Follow the [stopping rules](protocol.md#separation) before repeating a collection. Seed and source commitments are local, with no independent timestamp.
