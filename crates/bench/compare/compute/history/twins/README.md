# Can an Interior Probe Choose a Better History?

**A probe at the known peak of a hidden change improved mean return over an equally large probe on the training grid in all eight settings.** None of those comparisons passed the severe loss requirement. A table given the same interior observations exceeded even the best of seven neural averages selected separately for each world with perfect information. This experiment leaves open how to find an unknown peak.

The [earlier coverage experiment](../coverage/README.md) changed the available actions on familiar tasks. Here we used familiar tasks only to develop and validate the rules. The 4,096 blind jobs each used a new transition law. Each law has two versions with the same observations at every training state but different consequences for actions in a central region.

## What Could the Learner Know?

Each of two independent blind panels drew 1,024 new laws from each of two families. Ramp has a variable threshold in the effect of the coordinate. Load has a saturating effect. In each law an unknown change to transition probabilities can take either sign. Both worlds generate exactly the same observations on all five training anchors. The change peaks at 1/2 and vanishes outside the open interval from 1/4 to 3/4. It favors opposite ends of the action menu under the two signs. The [protocol](protocol.md#worlds) gives both formulas.

The learner starts from scratch on each new law. The selection rules and fixed controls transfer from the familiar tasks. We trained on one or all three actions per state. Every policy could use every legal action. All neural candidates fit the same masked Double Q loss with Adam at 0.004. Target copies every 28 updates supply the nine most recent checkpoints. Each checkpoint has the same age in the short and full fits. We used double precision for training and rounded neural scores to single precision for decisions.

At budget T, full training costs 30T observations. Short training stops 84 updates earlier, freeing 2,520 labels. A probe gets 140 independent observations for each of six states and three actions at a single coordinate. We paired the random draws across probes and signs. All methods are evaluated on 96 starts at 16 unseen coordinates. None of the probe coordinates is a test coordinate.

| Method | Data and Choice |
|---|---|
| K | Use the development winner among seven parameter averages. U always uses uniform weights. F uses the last model. |
| S | Rank all seven full averages by empirical return on the same observations used to train them. |
| X | Take S's rule index from another fit on the same law and mask with independent initial weights and training draws. Deploy it on the primary fit. |
| A | Rank seven short averages using fresh observations at either 1/4 or 3/4. |
| I | Rank those same averages using fresh observations at 1/2. J uses either 3/8 or 5/8. |
| O | Apply the index chosen by I in the opposite world, with the same probe location and random draws. |
| P | Plan from full training observations. Choose the type of table on development. |
| H | Plan from the short training observations and the center probe used by I. Tune the type of table separately on development. |

We [developed](../../../../measurements/samples.md) (`development.tsv`) on 64 fresh fits each of Recovery and Throughput. We used exact returns under those old laws to [fix the choices](../../../../measurements/samples.md) (`selected.tsv`) by mask and budget. With one visible action, K used an exponential average with incoming weight 0.5 at 336. At three it used the last seven checkpoints. Both used uniform weights at 672. These choices also break ties for full ranking. The short fit has its own tie choices. P used quadratic regression in all four settings. H used local interpolation with one visible action and quadratic regression with three. Both searches included pooling and a regularized local planner. We [validated](../../../../measurements/samples.md) (`validation.tsv`) on 128 more fits of the old tasks before either blind panel.

## Return at Unseen Starts

The table shows mean exact discounted returns over both signs, both blind panels, and the 96 test starts. Each row includes 2,048 independent laws. The four rows for each family share the same laws, training draws, and probe samples. Both budgets read the same fits. S ranks averages using the full training data. A and I trade the same 84 updates for a probe at an old or new coordinate. P and H are empirical planners using the data available to S and I respectively. The [policy results](../../../../measurements/samples.md) (`matrix.tsv`) give both signs separately.

| Family | Actions | T | Fixed K | Training S | Anchor A | Interior I | Full Table P | Interior Table H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ramp | 1 | 336 | 0.782072 | 0.783507 | 0.782159 | 0.790106 | 0.796251 | 0.865833 |
| Ramp | 1 | 672 | 0.784052 | 0.785505 | 0.784293 | 0.790701 | 0.798167 | 0.867162 |
| Ramp | 3 | 336 | 0.795901 | 0.796242 | 0.794670 | 0.808066 | 0.799307 | 0.854458 |
| Ramp | 3 | 672 | 0.799743 | 0.799747 | 0.798913 | 0.812183 | 0.803049 | 0.858943 |
| Load | 1 | 336 | −0.019277 | −0.017711 | −0.018762 | −0.012321 | −0.008917 | 0.038340 |
| Load | 1 | 672 | −0.016135 | −0.015378 | −0.015843 | −0.010731 | −0.008305 | 0.038862 |
| Load | 3 | 336 | −0.006302 | −0.006029 | −0.007591 | +0.001724 | −0.003553 | +0.032040 |
| Load | 3 | 672 | −0.002800 | −0.002702 | −0.003692 | +0.004852 | +0.000355 | +0.035032 |

Averaging the two exact values matters. Transition probabilities multiply across stages. The return under a law with no perturbation can differ from the average of its two perturbed returns.

## What Did the Probe Change?

I and A use exactly the same short fit and the same number of extra labels. Only the location changes. The intervals below are adjusted paired normal intervals rounded outward. **Each risk refers to the union over paired worlds.** A decline of at least 0.025 under either sign counts once among 2,048 laws. If only one sign suffers in every affected pair, the risk under a random sign is half this value. The first counts compare I with A directly. The last counts concern the different question of severe losses **against P** when switching from A to I.

| Family | Actions | T | I Minus A [Interval] | Severe Declines / Gains | Upper Risk | New / Avoided against P |
|---|---:|---:|---:|---:|---:|---:|
| Ramp | 1 | 336 | +0.007946 [+0.007031, +0.008861] | 40 / 505 | 3.32% | 30 / 238 |
| Ramp | 1 | 672 | +0.006409 [+0.005624, +0.007193] | 23 / 403 | 2.23% | 30 / 200 |
| Ramp | 3 | 336 | +0.013396 [+0.012355, +0.014437] | 35 / 906 | 3.01% | 45 / 428 |
| Ramp | 3 | 672 | +0.013269 [+0.012279, +0.014259] | 34 / 877 | 2.94% | 41 / 461 |
| Load | 1 | 336 | +0.006441 [+0.005675, +0.007207] | 26 / 418 | 2.43% | 43 / 264 |
| Load | 1 | 672 | +0.005112 [+0.004445, +0.005780] | 31 / 306 | 2.75% | 36 / 231 |
| Load | 3 | 336 | +0.009315 [+0.008507, +0.010122] | 20 / 574 | 2.03% | 48 / 442 |
| Load | 3 | 672 | +0.008544 [+0.007827, +0.009261] | 9 / 533 | 1.25% | 35 / 392 |

All eight mean comparisons favored I on both panels. Every median interval also lay above zero. The [largest decline](../../../../measurements/samples.md) (`cases.tsv`) against A was 0.070177 on Load at one visible action and 672 updates, positive sign, panel B, index 294. Across settings the mean of the worst 103 changes per setting ranged from −0.02581 to −0.01790. For this tail calculation each law contributes its worse sign.

Against P, I reduced severe losses relative to both A and S in all 16 [paired tests](../../../../measurements/samples.md) (`harm.tsv`). Each panel had fewer losses in each comparison. The largest two-sided probability was below 0.0000000001. Even so, I still lost severely against P in 466 to 1,331 of 2,048 laws per setting. On Load with full coverage at 672 both methods suffered 431 of the same severe losses. Switching to I introduced 35 and avoided 392. It had only nine severe declines directly against A.

### Which Information Helped?

- **More training or new observations?** Against S, I gained 0.004647 to 0.012435 in mean and suffered 133 to 305 severe declines. A trailed S by 0.000466 to 0.001572 in sample means. Both comparisons change training length and independence of the ranking labels. At one visible action, both probes also supply information on actions absent from the training mask.
- **Does the sign matter?** At the same probe location, swapping the observed sign changed the [selected index](../../../../measurements/samples.md) (`choices.tsv`) for 1,452 to 1,910 laws per setting. I gained 0.012386 to 0.029669 over O in mean. Five comparisons passed the joint gain rule. These five `gain` entries in [the contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) are diagnostics. None enters the 40 required comparisons for I. The remaining three had six or seven severe losses. O deliberately supplies incompatible information. A gain against O cannot justify deployment.
- **Does the location matter?** I exceeded J in sample mean by 0.001530 to 0.003864. J probes an interior point where the perturbation is smaller. This comparison is descriptive. The center probe benefits from knowing where the change peaks. It does not test a way to discover that location.

### What If the Probe Sign Were Independent?

Consider picking either of the two probe signs with equal probability, independently of the deployment sign. Keep the same underlying law, training fit, and random draws. Conditional on either deployment sign, this policy uses the candidates from I and O equally often. Its mean change from A is therefore `(I − A) − (I − O) / 2`. The [paired contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) give these post hoc estimates over 2,048 laws per cell.

| Family | Actions | 336 Updates | 672 Updates |
| --- | ---: | ---: | ---: |
| Ramp | 1 | −0.000998 | −0.000811 |
| Ramp | 3 | −0.001439 | −0.001443 |
| Load | 1 | −0.001144 | −0.001080 |
| Load | 3 | −0.001086 | −0.001385 |

The observed gain disappears under this change even with the peak known. Both possible probes still contain a perturbation. A probe drawn from an unperturbed law at the same position would be a separate control. The eight cells reuse laws within two families, so these estimates cannot establish how the ordering transfers to another family.

### Is Choice among Averages the Bottleneck?

The [upper bounds](../../../../measurements/samples.md) (`oracle.tsv`) compare the best common index for both signs with the best index for each sign, given exact knowledge of the laws and fitted candidates. At the short endpoints, revealing the sign to this evaluator added 0.005628 to 0.013129 in mean. I fell 0.003750 to 0.004801 short of the best choice by sign. Yet H **exceeded even that best choice** by 0.026430 to 0.071950. Better ranking alone cannot close the observed gap with these seven candidates.

H uses the probe to fit a transition and reward model. I can only select among policies trained before probing. This difference in how the observations enter the policy prevents attributing H's advantage to the model class alone. Continuing neural training with the same interior observations could change the candidate set and its upper bound.

H exceeded I by 0.030180 to 0.076461 in mean and passed the joint rule in six settings. In the two remaining comparisons, both at 336 with full coverage, H lost severely on 28 Ramp and 11 Load laws. In the opposite direction I lost severely on 1,776 to 2,048 laws per setting. The worst loss was 0.421587 on Ramp at one action and 672 updates in panel B, index 11, positive sign.

The development choice of table also had room for improvement. With full coverage the local table using the center probe exceeded H's quadratic fit by 0.00743 to 0.01067 in sample means. Comparing H with P after the fact gave gains of 0.03468 to 0.06958 in mean. Neither sign produced a loss as large as 0.025. The worst was 0.02384. To check that last calculation, take the minimum of `outcomes.diff(row, "H", "P")` over the [paired records](values.py) for each law. H versus P changes the data allocation and can change the chosen planner. This exploratory result gives no registered risk guarantee.

## How Much Did the Training History Help?

S exceeded K in sample mean by 0.000005 to 0.001565. Three of the eight adjusted lower bounds exceeded 0.0005. None passed the risk test, with 106 to 243 severe declines. S exceeded F by 0.003009 to 0.008976 in mean. On Ramp with full coverage at 672, the change against K had an interval inside the parity margin. But S lost severely in 243 laws, and K in 225. Both suffered severe losses under opposite signs of 143 of the same laws.

Relative to the donor X, S gained 0.001008 to 0.001800 in sample mean. Five adjusted lower limits cleared 0.0005. The 140 to 302 severe losses per setting prevented any joint gain. The donor controls the law, layout, and masks. These results give no registered evidence that matching the chosen index to the exact training history meets the joint criterion.

S trailed P by 0.002476 to 0.012744 in every setting. I beat K by 0.005404 to 0.012440 in mean but had 65 to 342 severe losses. I trailed P with one visible action and led P with three. Neither S nor I passed any of the comparisons required by the [recommendation rules](../../../../measurements/samples.md) (`decisions.tsv`).

### Unsupported Actions at Known States

Take a uniformly drawn start at a training anchor. With one visible action, the probability of taking at least one action absent from that state's training labels during the episode ranged from 85.1% to 87.5% for S, 85.6% to 87.8% for I, and 80.4% to 83.3% for H, averaged over signs. The calculation propagates first visits. It counts an episode once even if later actions also lack support.

For A this probability ranged from 85.5% to 87.6% under the training mask alone. Including the anchor probe lowered the range to 67.8% to 71.3%. A sees every action at one old coordinate. Interior probes add no observations at old coordinates. Full coverage gave zero unsupported visits at anchors. Every gap start is outside training state support even at full action coverage. An unsupported action remains legal. Its frequency alone cannot identify a loss in return.

## Interpreting the Tests

One unit contains both signs, one primary fit, one donor, and all budgets and masks. The unit for uncertainty is the sampled law. We average changes over the two signs before constructing a mean interval. The severe event criterion asks whether a decline of at least 0.025 occurs under **either sign**. Count a law once per direction. Opposite signs can produce events in both directions. This is a risk over pairs of possible worlds. It differs from the probability of a severe loss under a randomly drawn sign.

We split 5% family error across 72 two-sided paired normal intervals (2%), 144 one-sided exact binomial limits (2%), and 16 two-sided exact McNemar tests (1%). A useful gain requires an adjusted lower mean limit above 0.0005, positive means in both panels, and a severe loss upper bound below 1%. Six events fail the risk criterion. A useful loss reverses the comparison. Parity requires the mean interval strictly inside ±0.0005 with both risk limits below 1%. The risk flags in the [contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) apply independently of the mean criteria.

Normal mean intervals are approximate and conditional on the fixed development choices. As a separate check, the 942nd and 1,107th ordered changes give a distribution free median interval with each tail probability at most 0.02 / 144. These intervals describe typical changes and give no coverage guarantee for the mean. All registrations remain in the adjustment despite shared data. Rows marked `descriptive` have no inferential decision.

## Costs and Checks

The [standalone comparison](../../../../measurements/samples.md) (`costs.tsv`) gives each deployable method 10,080 or 20,160 observations. At 336, the probe replaces one quarter of the training budget. At 672 it replaces one eighth. A, I, and J use 42 predictions and empirical backups for ranking. S uses 210. X costs a second full fit, and O requires an unavailable world. Both are diagnostics. P uses 90 planning backups. H uses 108. Only development needs the exact old task laws.

One neural decision uses one forward pass with 227 double precision parameters occupying 1,816 bytes. The cost table charges K and U 18,160 bytes for nine copies and one average. Ranking needs 29,056 bytes for nine copies and seven averages. X can reuse that storage sequentially for the two fits. These counts omit the online parameters, Adam moments, target, activations, transient gradients, empirical observations, audit copies, and allocator overhead. At 672 the fixed control K coincides with U. K can update one average as checkpoints arrive. The worker uses the shared ring to recover all candidates. For decisions inside the gap the selected table policies need 432 bytes for their action values or quadratic coefficients.

The [paired harness](../../../../measurements/samples.md) (`panels.tsv`) ran four trajectories per law for the two masks and two initializations. It shared training prefixes across budgets and used common uniforms for five probe outcomes. Each job used 80,640 training labels from 67,200 distinct draws and 12,600 probe labels from 2,520 distinct draws. The blind panels together cost 11,010,048 optimizer updates. Each old task panel used 344,064 updates. Screening K on old tasks also required 688,128 exact policy evaluations counted by start. P and H required 196,608 each.

Ten old task debugging jobs added 26,880 updates. Eight omitted gap predictions. A [controlled stop](protocol.md#before-either-blind-panel) after development and validation added 688,128 updates. No blind worker started on that attempt. The new collection reproduced both old task payloads and the locked choices exactly after we corrected a descriptive median interval and added checks.

Two local workers used the shared machine [HW4](../../../../measurements/hardware.md) on x86-64 Linux with Python 3.15.3 and Rust 1.101.0. The [build helper](build.py) imports the [masked loss](../missing/worker.rs), [learner](../learn.rs), and [action order](../missing/sampling.rs). It compiles with Rust edition 2024, optimization level 3, and one code generation unit. Workers return results in seed order. Panels run sequentially. Development, validation, and the two blind panels took 6.30, 6.02, 103.46, and 92.82 seconds. Scoring old tasks and freezing choices added 7.63 seconds. Checking validation added 11.36 seconds. These clocks exclude compilation and final review.

Mean fitting times for S ranged from 9.10 to 18.57 milliseconds, compared with 6.13 to 16.26 for I. Drawing the center observations took about 32 microseconds. K's inference averaged 215 to 324 nanoseconds per state over batches of 96. These component clocks include contention and shared prefixes. The tables count the work of ranking and planning without assigning them a measured standalone time. Empty inference fields for S, X, A, I, J, P, and H mean that we did not time those selected policies separately. We draw no conclusion about end-to-end speed.

Reviewing a verified backup took 373.87 seconds. A separate calculation from raw action bytes and observation aggregates matched the 120 pairs of panel means, both directions of severe losses, all 16 paired event tables, and the median intervals. Direct binomial sums verified all 144 risk limits to displayed precision.

An isolated source copy regenerated all ten files on a second x86-64 Linux CPU ([HW8](../../../../measurements/hardware.md)) with Python 3.12.3. It used the same Rust version and optimization flags with prebuilt binaries, compiler paths remapped, and symbols stripped. Two workers ran in order by panel. The four uncompressed payloads, choices, and deterministic results matched. Reviewing that repeat took 349.57 seconds. Neither repeated computation adds statistical observations.

## Reproduce

Use the Python standard library with Python 3.11 or newer and Rust 1.91 or newer. Run from the repository root. These checks require no data or network access.

```sh
study=crates/bench/compare/compute/history/twins
(cd "$study/.." && sha256sum --quiet -c twins/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_twins.py"
python3 -BS "$study/build.py" --test
```

To [review](audit_twins.py) a restored collection, set `records` to the folder containing exactly the [ten archived files](records.sha256). The check rejects missing, extra, or changed inputs and checks the compact tables.

```sh
python3 -BS "$study/audit_twins.py" --records "$records"
```

The [reader](read_twins.py) reconstructs masks and every empirical outcome count using a separate [counter](../missing/count.rs) with the specified reading intervals. It checks all first fits per family and panel by direct sampling and verifies their recorded actions from the saved weights. It also checks that overlapping copies match exactly. The other fits store actions for each candidate. The [evaluator](values.py) checks every policy value using forward propagation and backward induction. Repeating the optimizer requires a new collection.

To reproduce the four panels without an archive, use a new directory. The [collector](collect_twins.py) checks the two old task payloads and the fixed choices before proceeding. The fresh review matches the [uncompressed payloads](../../../../measurements/samples.md) (`payload.tsv`) and every deterministic result, allowing variation in timings and compression.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/twins.XXXXXXXX")
python3 -BS "$study/collect_twins.py" --records "$work/records"
python3 -BS "$study/audit_twins.py" --records "$work/records" --fresh
```

A failed worker can leave a prefix without final metadata or records from concurrent jobs. Preserve partial runs and follow the [stopping rules](protocol.md#separation). The local digests give no independent timestamp or external custody.
