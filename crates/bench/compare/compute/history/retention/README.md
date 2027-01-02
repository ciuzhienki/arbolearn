# Retaining History Under Unknown Changes

**Keep predictive weighting experimental.** It raised return when stable and synchronously changing tasks were equally likely. The advantage came from stable environments. The fixed control won on average after either type of change. Adaptive memory failed the asynchronous return bound and five of six safety bounds, despite beating cumulative history in both changing environments. Only [five of eleven requirements](../../../../measurements/samples.md) (`decision.tsv`) passed.

## Confirmation

The [protocol](protocol.md) fixed all comparisons before the independent panels. Each estimate below is the paired return of evidence-weighted memory A minus its comparator. F chose one fixed half-life for each task, coverage, and budget, with the regime unknown. M reused the same eight histories without evidence. The family uses one-sided Bonferroni correction across five approximate mean lower limits and six exact risk upper limits. The [bootstrap check](../../../../measurements/samples.md) (`means.tsv`) led to the same decisions on means, with slightly lower limits after changes.

| Comparison | Mean | Lower Limit | Required Above | Result |
| --- | ---: | ---: | ---: | --- |
| Stable and synchronous vs. F | +0.000721 | +0.000578 | +0.000500 | Pass |
| Stable and synchronous vs. M | +0.001650 | +0.001495 | 0 | Pass |
| Stable vs. F | +0.002009 | +0.001832 | −0.001000 | Pass |
| Synchronous vs. F | −0.000567 | −0.000777 | −0.001000 | Pass |
| Asynchronous vs. F | −0.001008 | −0.001187 | −0.001000 | Fail |

The balanced gains against F were +0.000723 in panel a and +0.000719 in panel b. Asynchronous differences were −0.001007 and −0.001009. The [complete matrix](../../../../measurements/samples.md) (`overall.tsv`) also shows a balanced loss of 0.000385 against K with the regime known. Against cumulative history, the gain reached 0.014589 after a common change and 0.013993 after independent changes by context. This large contrast shrinks or reverses against tuned fixed memory. The balanced gain over the equal mixture was 0.003122 when both used A's readout.

## Concentrated Losses

Each [risk bound](../../../../measurements/samples.md) (`risk.tsv`) counts a seed once if A lost at least 0.025 against F in **any** combination of the two budgets and two coverage levels. Each cell below has 1,024 seeds and shows the count followed by the corrected upper limit. At most two flagged seeds could pass the 1% threshold. A seed may also have a large gain under another condition.

| Task | Stable | Synchronous | Asynchronous |
| --- | ---: | ---: | ---: |
| Dispatch | 8 (1.820%) | 61 (8.154%) | 39 (5.651%) |
| Reserve | 1 (0.734%) | 8 (1.820%) | 7 (1.680%) |

The [outcome table](../../../../measurements/samples.md) (`details.tsv`) instead counts a seed separately in each setting. Of 8,192 outcomes per regime, A declined 2,666 times in stable conditions, 3,954 after a common change, and 4,088 after local changes. Severe losses numbered 10, 72, and 47, with corresponding severe gains of 47, 26, and 7. The small [development screen](../memory/README.md) missed severe losses against F and overestimated the balanced advantage. Its selections also differed.

Dispatch at 336 updates with two visible actions accounted for 51 of the 61 synchronous flags and 35 of the 39 asynchronous flags. In a post hoc check of the worst case, panel a index 194, the common change arrived at update 300, leaving 37 new observations. A lost 0.078039 in mean return. At the final stage with context zero and state zero, A chose action 2, which lacked labels at that state. F chose action 0. The local expected reward difference was −0.2996. The policies differed at ten starts. This example illustrates how a legal action with missing observations can matter. It does not isolate a cause.

Separate change times spanned about 87 updates on average. At 336 updates about 30% of labels reflected the new law in both changing environments. In [the evidence traces](../../../../measurements/samples.md) (`evidence.tsv`), only about two of five contexts had changed 28 observations after the first local change. Under full coverage in Dispatch the mean short-history weight then reached 0.064, compared with 0.364 after a common change. These clocks measure different amounts of exposure. At 336 updates with full coverage in Reserve, the short-memory weight was higher under local changes (0.791 vs. 0.714), yet the paired return was lower relative to F (−0.000862 vs. −0.000339). The study cannot attribute the asynchronous loss solely to pooling. It also cannot establish performance on new states, unseen tasks, or changes with no successor signal.

## Design and Cost

Each fit used a fixed mask with two or three visible actions at each of 30 states. All actions remained available at deployment. C revalued the cumulative transition history at the current Double Q actions and target values. F selected a fixed memory including C. A used the previous batches' binary successor evidence to mix the same eight histories. M mixed all eight equally. U used the same training as M with A's readout. K knew whether the environment was stable (S), changing synchronously (J), or changing by independent context (L). K tuned its own memory and readout within each environment. No deployed learner observed the time or size of a change. All changes finished before either evaluation, with new draws at each visible action and update.

The [56 choices](../../../../measurements/samples.md) (`selected.tsv`) used 128 development seeds per task and exact expected returns. F, A, C, and M used the balanced S and J development returns. K alone could use L development values. F and K searched 64 configurations at each eligible setting, and A, C, and M searched eight readouts each. These comparisons are conditional on the selected configurations. The limits include sampling variation in the blind panels only. Repeating development might produce different choices. A better fixed search could reduce any advantage. The 32 validation seeds per task checked the workflow. Both blind panels completed before the effects were inspected. With 512 seeds per task and panel, the 1,024 independent draws within each task are the sampling units. Conditions, actions, and checkpoints within one draw share observations.

The [timing table](../../../../measurements/samples.md) (`timings.tsv`) separates dataset generation and masking from the [fit costs](../../../../measurements/samples.md) (`costs.tsv`). For each of 2,368 jobs the simulator generated three tapes of 60,480 observations using shared random draws, for 429,649,920 simulated observations. Every method at the same coverage uses the same observations. The 82,944 fits consume 4,137,799,680 labels with repeats across methods, including immediate rewards at the ten states without successors. Different controls sometimes selected the same history. Reusing those fits left 43,584 with two visible actions and 39,360 with three. Each fit uses 672 updates with an earlier readout at 336. Count only the 672 rows when summing the cumulative training columns. Count both budgets for the readout and inference columns.

The trainer made 1,672,151,040 online predictions and 41,472,000 target predictions. Each fit evaluated eight readouts at each budget, including seven streaming averages of nine snapshots. This gives 39,813,120 evaluation predictions across the full grid and every requested history. Deployment makes one prediction per decision. Online A and M allocate 17,536 bytes for their history tables versus 2,192 bytes for a single fixed history. All tables reserve space for the three actions. Each active averaging rule stores 227 double-precision parameters plus metadata. A alone computes 320 or 480 log likelihood terms per update using only observed successors. The fixed-work comparison controls observations and model calls, with unequal arithmetic and storage.

Workers processed S, J, and L in order, then full and reduced coverage inside each environment, then fixed histories in increasing order of half-life followed by M and A. Fit clocks include four diagnostic readings for A. Readout clocks cover parameter updates and network evaluations. The full panel clocks include selecting actions and serialization, and exclude transfers and local verification. Timing is descriptive and is sensitive to execution order and machine load.

The [per-model accounting](../../../../measurements/samples.md) (`usage.tsv`) is a post hoc summary of one selected configuration at a time. Each row pools 6,144 blind fits across tasks, regimes, and panels for a fixed budget and coverage. The `averaged` column counts how often the selected readout used an average. The median total adds fit time, the selected average updates, and one pass over 30 starts before taking the median. At 672 updates and full coverage this was 16.98 ms for A and 8.91 ms for F. At reduced coverage the corresponding figures were 14.16 ms and 8.75 ms. Shared data generation and candidate selection are separate. The four workers ran independent seeds concurrently. Their aggregate seconds sum elapsed times within workers, while panel wall time measures from starting the panel to writing its outputs.

Panel a at 672 updates and full coverage had a training median of 17.15 ms for A, 11.13 for M, and 8.77 to 9.23 for the fixed rules. Panel b gave 16.79, 10.91, and 8.71 to 8.89 ms respectively. These are medians of cumulative fit time, excluding the readout clocks. Training across all workers took 923.57 seconds in aggregate, parameter updates for averaging took 4.35, and evaluation took 4.49. The four panel runs took 243.59 seconds of wall time in total. Local preparation and checks took another 34.36 seconds. The end-to-end process including dispatch, transfers, and synchronization took about 483 seconds after compilation. Of the roughly 205 seconds outside measured stages, setup took 37 seconds. The rest includes starting remote commands, transferring requests and results, and checking the transferred packages. These operations were measured together. The following times are in seconds.

| Panel | Fits | Aggregate Training | Aggregate Averaging | Aggregate Evaluation | Panel Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 15,360 | 168.99 | 0.85 | 0.86 | 44.50 |
| Validation | 2,048 | 23.82 | 0.11 | 0.11 | 6.53 |
| Blind a | 32,768 | 371.49 | 1.74 | 1.79 | 97.91 |
| Blind b | 32,768 | 359.26 | 1.65 | 1.72 | 94.65 |

## Independent Replay

The primary simulation used four workers on a shared Linux x86-64 virtual machine ([HW11](../../../../measurements/hardware.md)) with Python 3.12.3. A second run used four Linux AArch64 workers on [HW1](../../../../measurements/hardware.md) with Python 3.14.4. Both used Rust 1.101.0, the 2024 edition, optimization level 3, one code generation unit, stripped symbols, and the default target CPU. Local staging and scoring used Python 3.15.3. The second worker targeted `aarch64-unknown-linux-gnu` with Zig 0.17.1 as the C linker. The controller checked each panel before issuing the next one. The two hosts could run different panels concurrently. This comparison measures reproducibility under these particular builds. Contention and different hosts limit speed comparisons.

The [per-task fingerprints](../../../../measurements/samples.md) (`architecture.tsv`) matched between architectures for 40,615,872 deterministic bytes across all four panels. The fingerprints cover the input requests, masks, change times, action decisions, and recorded short-memory weights. They exclude stage clocks and do not cover unrecorded model parameters or intermediate Q scores. The [second run](../../../../measurements/samples.md) (`replication.tsv`) reproduced all selections, deterministic work counts, and decisions. Review took 47.27 seconds. A separate review of the primary archive from the minimal source files under Python 3.11.18 took 56.84 seconds.

## Reproduce

Use Rust 1.95 or newer and Python 3.11 or newer. The [source manifest](source.sha256) covers the reference learner, sampler, experiment code, protocol, and [seed commitment](commitment.sha256). These ordinary checks run from the repository root without a network connection or experiment archive.

```sh
study=crates/bench/compare/compute/history/retention
(cd "$study/.." && sha256sum --quiet -c retention/source.sha256)
python3 -BS "$study/test_retention.py"
python3 -BS "$study/program.py" --test
```

For archive review set `records` to the directory containing the [ten required files](records.sha256). Missing, extra, or altered records fail the review. The reviewer recomputes the choices, outcomes, and decisions. It checks every selected policy by forward and backward evaluation and independently reconstructs the evidence for the first seed in each task, environment, coverage, and panel. This diagnostic covers 48 trajectories using direct probability products. The [production method](../memory/window.rs) uses log likelihoods before decaying the counts and writes the mixed weights back after each batch.

```sh
python3 -BS "$study/review.py" --records "$records"
python3 -BS "$study/cross.py" --records "$records"
python3 -BS "$study/usage.py" --records "$records"
```

For fresh training from source alone, use a new directory. The default is two CPU workers. The replay verifies [worker payloads](../../../../measurements/samples.md) (`payload.tsv`), policy decisions, counts, and summaries. The timing and compressed bytes may differ.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/retention.XXXXXXXX")
python3 -BS "$study/run.py" --records "$fresh" --workers 4
python3 -BS "$study/review.py" --records "$fresh" --retrained
python3 -BS "$study/cross.py" --records "$fresh"
```

For a cross-architecture check, train on each host as above using the same toolchain. Point `other` to the second set of records. One host can also verify its own outputs against the published task fingerprints.

```sh
python3 -BS "$study/cross.py" --records "$fresh" --compare "$other"
```
