# Can a Discounted Tail Warn Against Freezing a Search?

This protocol is fixed before evaluating the new seeds. Keep the default depth unrestricted. The [previous experiment](gate.md) froze 1,793 Contracts roots whose first two return ranges were disjoint. It erased 219 gains over the shared eight-visit prefix. The primary question is whether allowing the observed change to persist can protect such gains at matched recurrent cost. The second question is whether separate calibration of the two continuations adds value.

## One Tree and Two Continuations

Use the [existing trust and menu fits](README.md). A singleton takes its only action without search. Otherwise start one 128-visit halving search. Pause after eight visits and keep the same tree, root schedule and menu throughout. The choice is whether to freeze expansion at the deepest resolved node or leave depth unrestricted. Both continuations finish 128 visits. They can change the pilot recommendation.

Apply the [two-depth checks](gate.md#decision-rule-fixed-before-evaluation) unchanged. An unvisited legal action, including a zero-prior action, blocks freezing. So does a live, positive-discount continuation with no second observation. For all other menus replay the same two columns of returns once, retaining rewards, discounts and covered chance probabilities. Write them as `Q1` and `Q2`. For each action form the following scenario.

```text
T = Q1 + (Q2 - Q1) / (1 - gamma)
low = min(Q1, Q2, T)
high = max(Q1, Q2, T)
```

Use the task's discount per environment step, 0.9 for all three tasks. This scenario repeats the first observed correction with geometric decay. It is exact for a forced chain with the same fitted reward, discount and critic at each subsequent step. On general trees the correction can disappear, grow or reverse. In particular a chance transition can reveal an outcome within one environment step. This is a stress test with no coverage guarantee. A missing or invalid discount outside `[0, 1)`, a non-finite extrapolation or an unrepresentable margin keeps the search open.

Choose the leader by `Q1` and move its lower endpoint down one floating-point step. Move the largest rival upper endpoint up one step. Subtract the latter from the former, round down by one step and clip at zero. Call this margin `m`. Assign zero to singletons and roots failing the observation checks. A positive margin requires the original two-depth test to pass. On the old worst Contracts case, the extrapolations for actions 5 and 7 are 6.1875 and 7.3125. This must veto the previous freeze. Keep that case outside the new evaluation.

## Calibrate Whether to Eliminate Full Depth

Number FrozenLake, CliffWalking and Contracts from 0 through 2. For each task use streams 0 through 31. The base is `0x7461_696c_0000_0000 + task * 1000000 + stream * 4096`. Fit prior trust at offsets 0–63, menu width at 256–382 and continuation pruning at 512–638. Assess all offsets 1024–1151 only after freezing the three fits. The same protocol applies to every task and stream.

On each of the 127 continuation calibration roots use only the pilot to establish eligibility. When `m = 0`, stop the calibration run there. When `m > 0`, continue the pilot with the cap and independently run the full schedule from the same initial prediction. Use [CandidateCalibration](../../../../crates/validation/src/search.rs) at the existing risk 0.1 on these eligible roots. The two slots are freeze and full, the forecast is `[m, 0]` and the labels are the independent verifier values of the actions produced by those two searches. Ties use exact verifier equality. A strictly better full action gives score `m.next_up()`. All other scores are zero. For `n` eligible roots use the one-based rank `ceil((n + 1) × 0.9)`. An unattainable rank or empty sample gives radius infinity.

Eliminate full depth only when the retained set consists of freeze alone, equivalently `m > radius`. Otherwise take the original full search. Under exchangeability of eligible roots conditional on the earlier fits, the chance of pruning a strictly better verifier continuation on a new eligible root is at most 0.1, marginal over calibration and the new draw. This says nothing about loss magnitude, true values, or the conditional error rate among actual freezes. When both continuations remain, playing full can also forgo an improvement. The mask gives no bound on this loss.

## Comparisons and Costs

Record the prefix, full search, unconditional freeze, old two-depth gate, positive-margin tail and calibrated tail. Commit to the last arm online before inspecting any label or independent control. Check its action, visits, recurrent rows and depth against the selected control on every root. Reconstruct the two other gates from those controls using only their pilot decisions. Report each arm with its own prefix included. Diagnostic control runs and printing are outside deployment costs.

Each non-singleton needs one initial prediction. The online check adds a root scan and at most two columns of replay over eight visited edges, linear arithmetic in menu width, a two-slot mask and a pilot traversal if freezing. It adds no model calls. For calibration count the two arms including their own prefixes when eligible, otherwise count only pilot rows. Both eligible arms share one initial prediction. The experiment generates all three independent fits and solves the true task on every trial, but only eligible calibration roots read verifier labels. The true values enter only test diagnostics. Report extra calibration rows per fit and the number of test decisions needed to recover them from average savings over full depth. Separate sample collection, initial predictions, CPU work and elapsed time from recurrent row counts.

Use all 128 roots per fit. Report paired differences of mean regret and one standard error across 32 fits per task. Count every action change and classify true gains or losses at tolerance `1e-9`. Retain every disagreement, including ties. Count useful and harmful changes versus prefix that each arm erases. Give the largest individual losses. Report eligible counts, zero and infinite radii, and verifier pruning errors on eligible roots and among freezes separately.

For each fit compare to random freezing at the same expected row cost. Divide the arm's total recurrent savings against full by unconditional freeze savings. Use that probability on non-singletons to compute the expected change in regret from the paired outcomes. Omit this comparison for a task if any fit has an invalid denominator or infeasible probability. Do not use the random control to decide a freeze. Require lower regret on Contracts than matched random freezing, with the upper end of the two-standard-error range below zero, and no clear increase against full search on either grid before recommending further study. If the calibrated and uncalibrated gates coincide, report no incremental effect. No result from this panel alone changes the default.

## Output Contract

Each group starts with its record type. Offsets are relative to the calibration or test split. A rejected calibration root has six trailing dashes. Values in the training rows and `verifier` in the test rows use the independent model. The `reason` field describes the old two-depth rule and takes `forced`, `missing`, `shallow`, `overlap` or `separate`.

```text
tail_train,task,stream,offset,width,reason,margin,prefix_rows,freeze_rows,full_rows,freeze_action,full_action,freeze_value,full_value
tail_fit,task,stream,eligible,radius
tail_panel,task,stream,offset,width,reason,margin,arm,visits,rows,depth,action,regret,verifier
```

Expect 12,192 training rows, 96 fits and 73,728 test rows. Each fit emits 127 training rows, then its radius, then the 128 test roots with arms `prefix`, `full`, `freeze`, `gate`, `tail`, `calibrated` in that order.

```sh
cargo test --locked --release --example budget tail_ -- --test-threads=1
cargo test --locked --release --example budget tail_depth_panel -- --ignored --nocapture --test-threads=1 > target/tail.log
```
