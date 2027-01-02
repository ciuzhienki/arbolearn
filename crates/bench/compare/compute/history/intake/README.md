# Using a Probe to Update a Policy

**Stop both proposals at the development screen.** Training with the center probe gained 0.02434 in mean return over using it to choose a model after the same number of optimizer updates. Direct local planning with the same observations still led the trained policy by 0.01075. Restarting the parameter average at the first informative checkpoint lost 0.00117 to a tuned fixed readout. Keep the existing defaults. No confirmatory panel ran.

The [protocol](protocol.md) separates two questions. Does restarting the average when the learner sees a new coordinate improve a given training trajectory? Should the new observations enter training at all? A table can use them directly, and a selection rule can use them to choose among existing models.

## What Could the Learner Know?

Each law belongs to one of the two familiar families from [paired worlds](../twins/README.md). The learner observes one or all three actions per state at five anchors. A localized change in transition probabilities can favor either end of the action menu in the gap between 1/4 and 3/4. Both signs give identical observations on the anchors. An independent observation at the known peak, 1/2, can distinguish them. The simulator supplies all three actions there. A separate smooth control samples the unperturbed law directly. Averages across opposite signs can yield different results because successive transition probabilities multiply.

The [fixed choices](../../../../measurements/samples.md) (`selected.tsv`) use exact returns on 64 development laws per family. They can depend on family, coverage, budget, and in some cases schedule. We used another 16 laws per family for process checks. Screening drew 64 new laws per family and used 16 new coordinates disjoint from every training, probe, and development coordinate. The 96 starts cover three stages and two conditions at each position. This experiment tests new laws and states in known families with an ordered coordinate. It assumes direct sampling at a known peak, and cannot establish performance when the peak is unknown.

## Why Compare Two Schedules?

Both schedules use 84 probe batches and the same anchor observations. One begins after T − 252 steps, the other after T − 168. The first includes probe observations in all nine retained checkpoints. The second includes them in the last six. Restarting the average therefore chooses between two fixed suffixes using observable timing. It does not learn the arrival schedule, locate the peak, or estimate the reliability of a label.

An average that beats an imperfect development choice might still trail a single fixed suffix. The [screen](intake_results.py) requires comparisons to both component suffixes and to independent development choices with and without knowledge of the schedule. It groups repeated observations within each law. Its severe event checks concern mean deployment return over 96 starts. Individual starts have separate descriptive checks.

The two schedules change probe density and alignment with target copies as well as arrival time. At the first affected copy they have seen nine and fourteen probe batches respectively. Within each schedule the neural readouts share the training trajectory and data. Between schedules there is no way to assign an effect to the arrival time alone.

## What Enters the Learner?

The [worker](worker.rs) shares the anchor prefix and branches with the optimizer state intact. At a probe step it uses either observations at the central coordinate, observations at an existing anchor, or a replay of an earlier anchor batch. In the replay control the new observations enter only the ranking step. All three paths take the same number of gradient steps. Deployment on an unseen coordinate uses one neural prediction or an empirical plan.

The [build helper](build_intake.py) adapts the existing masked learner in memory. It checks each substitution. The [independent update](direct.rs) reconstructs the gradient and optimizer state for witness paths without the learner's target cache. The [reader](intake_data.py) checks the ordering and contents of the batches, reconstructs sample counts, and verifies readouts from the saved witness parameters.

### Which Comparisons Hold the Data Fixed?

The following symbols identify the [registered comparisons](protocol.md#which-policy-is-deployed). Each schedule consumes the same ordered sequence of 84 probe batches and the same ordered anchor batches. Early and late schedules interleave those sequences differently.

| Policy | Use of Observations | Choice of Readout |
| --- | --- | --- |
| R and X | Train on the center probe | Restart after arrival or exchange the two suffixes |
| K and D | Train on the center probe | Tune over 19 choices for the mixture or for each schedule |
| U6 and U9 | Train on the center probe | Always average the last six or all nine copies |
| B | Train on anchors for all updates | Tune over 19 choices |
| A | Probe an existing anchor and train on it | Tune by schedule |
| I | Stop 84 steps earlier and rank with the center probe | Score 19 short models on the empirical probe law |
| Y | Replay the first 84 anchor batches in place of probe updates | Use the center probe only to rank 19 models |
| H | Fit an empirical model to anchors and center | Tune over four planners |

D against Y matches the number of optimizer steps. It still changes how the learner uses both earlier observations and new ones. AD and YD apply D's chosen index to the anchor probe and replay trajectories. The direct local planner interpolates empirical action values. It remains a separate control even when H selects it. The diagnostic I7 ranks only the original seven short averages.

T19 and N19 grant perfect knowledge of each policy's deployment return to choose one of the 19 candidates after continued or short training respectively. They give upper bounds on that particular decision for each fit. The same index can be suboptimal on the anchors or from an individual start.

## What Changed at Deployment?

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) and [paired differences](../../../../measurements/samples.md) (`effects.tsv`) weight both families, masks, budgets, schedules, and perturbed signs equally. Each of the 128 screening laws contributes 16 dependent outcomes. Each outcome is an exact policy return averaged over 96 starts. A severe decline costs at least 0.025. The last two columns count outcomes with a severe decline and distinct laws with any such decline. All changes subtract the second policy from the first.

| Pair | Mean Change | Adjusted Lower Limit | Severe Out of 2,048 | Laws Out of 128 |
| --- | ---: | ---: | ---: | ---: |
| R − K | −0.001170 | −0.001741 | 38 | 30 |
| R − U6 | −0.000822 | −0.001180 | 24 | 24 |
| R − U9 | +0.005960 | +0.005257 | 1 | 1 |
| R − tuned single checkpoint | +0.009715 | +0.007972 | 77 | 45 |
| R − D | −0.001099 | −0.001709 | 39 | 32 |
| D − I | +0.024066 | +0.021606 | 21 | 12 |
| D − Y | +0.024339 | +0.022088 | 18 | 15 |
| D − B | +0.054846 | +0.051770 | 1 | 1 |
| D − A | +0.052392 | +0.049181 | 4 | 3 |
| D − H | −0.010755 | −0.012031 | 266 | 85 |

The [12 registered limits](../../../../measurements/samples.md) (`decision.tsv`) include two repeated comparisons. K picked one of the ten averages in every cell, so it gives the same policies as tuning only those averages. H always picked local interpolation. The repeated checks contribute no independent evidence. Standard errors use differences within each law before combining the two family means. The approximate one sided normal limits use a Bonferroni correction across all 12 and condition on the development choices. They screen candidates for further work. Small samples and sparse changes limit their accuracy. A 1% risk per law still has about a 53% chance of producing no event in 64 laws.

### Why Did Restarting Fail?

At late arrival R uses six checkpoints. U6 beat U9 there by 0.011921 in sample mean. At early arrival R uses nine, yet U6 still led by 0.001645. Half the second difference gives the loss of R against U6 over the mixture. Exchanging the two choices made things worse. R beat X by 0.005138. A favorable comparison against X or U9 alone misses the advantage of always using six.

The tuned mixture K selected the last four, five, or six checkpoints. R trailed K on Ramp by 0.001970 and on Load by 0.000371. At one visible action it lost 0.002480. With full coverage it led by only 0.000139 in sample mean. K also led the schedule specific D by 0.000072 overall. Separate tuning brought no clear advantage. The [worst R loss](../../../../measurements/samples.md) (`cases.tsv`) against K was 0.078607 on Ramp, law 40, positive sign, one action, 672 updates, and early arrival.

### Where Did the New Information Help?

D exceeded Y in each of the 16 family, mask, budget, and schedule means. The gain was 0.029671 at one visible action and 0.019008 with full coverage. This advantage remained when Y and D took the same number of optimizer steps. Probe location and access to previously missing actions matter. D exceeded the corresponding anchor probe A by 0.052392 and AD by 0.052647. These differences concern a known peak. They say little about the cost of finding one.

T19 exceeded N19 by 0.027371 in mean. Training on the probe expanded the attainable return substantially. Yet even T19 trailed H by 0.001602 overall and had 35 severe declines on 19 laws. The difference was −0.002905 at one visible action and −0.000299 with full coverage. There were exceptions. T19 led H in four of the 16 cells, by as much as 0.001927 on Ramp with three actions, 336 updates, and late arrival. D trailed H in every cell. A stronger selection rule within this candidate set cannot catch H on the overall mean of this sample.

### What Did the Averages Hide?

Against full anchor training B, D improved unseen starts on smooth laws by 0.005304 in mean. On the original anchors under the perturbed signs, D lost 0.005939 on average. This exceeded the allowed cost of 0.001. The 207 severe declines there involved 92 laws. Reallocating 2,520 observations also reduces fresh evidence on the anchors, so the experiment cannot attribute the entire decline to forgetting during optimization.

The worst overall decline of D against H reached 0.082834 on Ramp, law 57, positive sign, early arrival, 336 updates, and one action. The [individual starts](../../../../measurements/samples.md) (`starts.tsv`) show another scale of loss. At coordinate 33/68, stage zero, condition one, D lost at least 0.025 to H in 787 of 2,048 outcomes. Its worst decline there reached 0.355491. The worst 103 changes averaged −0.171941. These are repeated outcomes from the same 128 laws.

Each row of that table uses a zero based start index, with condition varying fastest, then stage, then position. Columns give the smallest difference, the mean of the lowest 5% rounded up in count, and severe declines for each pair. The smooth version has 1,024 outcomes. For the training grid a position index refers to the sorted anchors for each layout. These diagnostics leave the registered decisions unchanged.

## Reading the Costs

Every deployable method buys 10,080 or 20,160 observations. All except B allocate 2,520 observations to the probe. In the [standalone costs](../../../../measurements/samples.md) (`standalone.tsv`), each neural method uses one prediction per decision. At 336 updates, D uses 10,080 online predictions and 260 anchor target predictions, plus 36 early or 24 late probe target predictions. At 672 updates the first two counts become 20,160 and 500. A can copy the needed target values from its existing cache. Y requires no probe targets but reads 2,520 earlier observations again. I avoids 84 gradient updates. I and Y each require 114 neural predictions and 114 policy backups for selection. A local planner takes 108 action backups and no neural training.

The storage estimates count useful payloads in bytes, excluding allocation and runtime overhead. A model has 227 double precision parameters. R needs one extra vector of 1,816 bytes. Ranking all 19 candidates can hold 34,504 bytes of policy weights. A replay entry takes eight bytes for its reward and one each for action and successor, giving 25,200 bytes for Y. Each empirical cell uses 12 bytes for a reward total and two counts. A local plan needs 912 bytes for 108 action values and six coordinates. These are illustrative representations. A fixed deployment grid can cache 96 one-byte actions for any policy.

The shared collector evaluates all methods. Its [costs](../../../../measurements/samples.md) (`costs.tsv`) include 36,120 distinct random draws for outcomes per law. The two anchor masks each consume 20,160 observations and share 6,720 draws. Four probe versions share 2,520 draws. The resulting 50,400 labels generate 292,320 training reads through repeated use of prefixes and batches. Work to verify counts and gradients belongs to the audit. The training clock includes optimizer updates and target refreshes. We deduct repeated cumulative times for common prefixes. The prediction clocks rotate the first candidate by law and cover all 19 policies. The average clock covers all ten averages. These clocks cannot rank individual methods by latency.

Across 288 laws this required 14,515,200 sampled labels and 2,806,272 optimizer updates. It took 84,188,160 online predictions, 2,223,360 target predictions, and 34,670,592 additional neural predictions for scoring candidates. The collector also ranks 19 candidates for I and Y by backward induction. This takes 4,104 policy backups per law across the three versions, two masks, both budgets, and both replay schedules. The four empirical planners share work. Together they require 2,808 action backups per law before verification and evaluation under the true laws.

An Intel Xeon CPU ran two independent Rust workers and one sequential Python check after each panel. Collection took 18.75 seconds across the three panels. Checks, tuning, and evaluation during collection took another 244.78 seconds. A second pass rebuilt the measurements from the original records and replayed all six witnesses. The whole command including tests and packaging took 521 seconds. Host load and scheduling can change these descriptive times. The original host used Python 3.12.3 and precompiled x86-64 executables built with Rust 1.101.0, the [fixed optimization flags](build_intake.py), paths remapped, and symbols stripped. The environment record includes hashes of both binaries. Building from source is the default.

## Ordinary Checks

Use Python 3.11 or newer and Rust 1.91 or newer from the repository root. The tests need no measurement archive or external dependencies. The Rust helper runs the probe fixture in a second process because the regional tests initialize the anchor grid once per process.

```sh
study=crates/bench/compare/compute/history/intake
python3 -BS "$study/test_intake.py"
python3 -BS "$study/build_intake.py" --test
```

## Verify or Collect

The [source inventory](source.sha256) covers the measured inputs including the [protocol](protocol.md), [seed commitment](commitment.sha256), [learner](../learn.rs), and earlier numerical helpers. All three roots were committed locally before development. This provides no outside custody. The [collector](collect_intake.py) freezes the tuned choices before validation and checks the complete validation panel before generating any screening payload.

Set `records` to the restored directory with exactly the [listed files](records.sha256). The full [review](review_intake.py) rebuilds both CPU programs. It checks every observed trajectory against the indexed simulation, independently counts successes, reconstructs the fixed choices, and evaluates saved decisions. It also trains the first law of each family and panel again and checks the exact witness bytes. The other weights require fresh collection.

```sh
(cd "$study/.." && sha256sum --quiet -c intake/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/review_intake.py" --records "$records"
```

To train all policies again without an archive, use a fresh directory. One worker suffices. Two can process independent laws. The [payload digests](../../../../measurements/samples.md) (`payload.tsv`) cover exact uncompressed decisions, observations, order checks, and checkpoint evidence. Fresh checks allow changes to clocks, hardware metadata, and compression. Floating point differences on another platform can prevent exact replay.

```sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/intake.XXXXXXXX")
python3 -BS "$study/collect_intake.py" --records "$work/records"
python3 -BS "$study/review_intake.py" --records "$work/records" --fresh
```
