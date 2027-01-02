# Using Training History for Decisions

**A uniform average of nine parameter vectors beat the selected single checkpoint on interpolation states in all six comparisons.** The [protocol](protocol.md) held out these states from training, target predictions, and the averaging probes. The uniform average passed the registered interpolation rule. Its small advantage over a tuned fixed average reversed on fresh seeds at 336 updates in Dispatch and Reserve. The [follow-up](shrink/README.md) estimates both differences at −0.000013. Direct policy transfer from Reserve to Service also reversed the single checkpoint result.

## Paired Returns

Each difference is a mean over 128 blind seed pairs. Returns average all eligible starting states in all three stages. The two budgets share one fit. The [development choices](../../../measurements/samples.md) (`selected.tsv`) maximize return on training contexts with independent seeds. Service uses the equally weighted scores of Dispatch and Reserve for all controls, including the single checkpoint. Its rows test these choices after training fresh learners on Service. The tasks and their 24 interpolation states are fixed. The intervals describe seed variation conditional on those choices.

| Task | Updates | Uniform Minus Single | Uniform Minus Fixed | Stable Minus Fixed | Confidence Minus Fixed | Reliable Minus Tuned Ranking |
|---|---:|---:|---:|---:|---:|---:|
| Dispatch | 336 | +0.01059 | +0.00025 | −0.00946 | −0.00059 | −0.00036 |
| Dispatch | 672 | +0.01303 | +0.00032 | −0.00815 | −0.00086 | −0.00065 |
| Reserve | 336 | +0.00696 | +0.00057 | −0.00405 | −0.00032 | −0.00163 |
| Reserve | 672 | +0.00808 | +0.00063 | −0.00577 | −0.00019 | −0.00030 |
| Service | 336 | +0.01299 | +0.00016 | −0.00835 | −0.00075 | +0.00028 |
| Service | 672 | +0.01374 | +0.00054 | −0.01057 | −0.00051 | +0.00045 |

For the descriptive uniform comparison, subtract the chosen fixed return from the uniform return in the [interpolation matrix](../../../measurements/samples.md) (`matrix.tsv`) for Huber. Development selected the last seven checkpoints for Dispatch at 336 updates and an exponential average with coefficient 0.25 elsewhere. The other four columns form the [24 registered contrasts](../../../measurements/samples.md) (`contrasts.tsv`). The approximate normal and bootstrap intervals each use 5% family error. The one-sided exact severe loss bounds use a separate 5% family. These do not give a joint 95% guarantee. The bootstrap has only 34 observations below its lower endpoint.

- **Uniform** won 649, tied one, and lost 118 comparisons against the selected single checkpoint. All six adjusted lower bounds were positive. No mean decline reached 0.025. Zero such losses in 128 pairs still permits a rate of 4.71% at the adjusted upper bound. A single start lost 0.15449 in the [worst Dispatch pair](../../../measurements/samples.md) (`cases.tsv`) at 336 updates.
- **Stable** discarded most of the trajectory. Mean final windows ranged from 1.91 to 2.60 checkpoints against a two-point minimum among the fixed averages. Every adjusted upper bound was negative. There were 571 losses, including 68 severe losses. A change in one pair can trigger a reset after an unchanged probe.
- **Confidence** had six negative means with intervals spanning zero. A sudden reversal after two identical predicted gaps can get full weight. The [audit](audit.py) counted no nonzero gap changes after zero variance in any of the 42 [cost rows](../../../measurements/samples.md) (`costs.tsv`). The [matrix](../../../measurements/samples.md) (`matrix.tsv`) includes a diagnostic penalty for shifts (`surprise`) and a smaller initial weight (`neutral`). No mean advantage over the fixed average emerged for either variant across all cells. In the [swap check](../../../measurements/samples.md) (`exchange.tsv`), changing the source of adaptive weights moved the return by less than two paired cluster standard errors in every cell. The final normalized confidence weight had a standard deviation of only 0.014 to 0.017.
- **Reliable ranking** passed no cell. The selected ranking scale was zero for Dispatch and Service, so these four comparisons used ordinary Huber. Reserve chose 1 at 336 updates and 0.25 at 672. Reliable ranking lost to both in mean return. The larger loss came at 336 updates. The adjusted normal interval was [−0.00244, −0.00082]. Reliable ranking used the same readout as its fixed competitor. Its measured ranking scale averaged 0.117 to 0.140 across cells. Using sample variance keeps noisy pairs weak even with many draws. The first two updates after a copy have zero weight. Two identical nonzero labels can then give a pair full weight. The `warm` diagnostic gives the first two updates unit weight.

## Limits and Failure Cases

Uniform reduced regret and gap error while improving agreement and optimal hits in each interpolation cell relative to the selected single checkpoint. Averaging nine Q predictions added 0.00012 to 0.00027 over uniform parameters at nine times the inference passes. The [full matrix](../../../measurements/samples.md) (`matrix.tsv`) contains all seven fits and 21 readouts. Its win counts always use the selected fixed Huber readout. The [contrast table](../../../measurements/samples.md) (`contrasts.tsv`) names each separate reference. True action differences within 1e-10 count as ties. Predicted ties use exact equality.

Outside interpolation the comparisons are descriptive. Retain uniform as an experimental baseline within a task and keep explicit fixed choices.

- On extrapolation states uniform gained 0.01036 to 0.01613 over single checkpoints, with six severe losses in 768 comparisons. Stable had 112 severe losses against fixed averages.
- Changing dynamics left all six uniform means positive but caused 77 severe losses in 768 comparisons. Reliable ranking lost 0.00508 and 0.00480 in Dispatch. It lost 89 and 82 pairs. It gained 0.00226 and 0.00175 in Reserve.
- Direct transfer to Service caused 152 severe uniform losses in 512 comparisons. Dispatch changed by −0.00022 and +0.00547 with 47 severe losses. Reserve changed by −0.01567 and −0.01928 with 105. Stable gained 0.00838 and 0.01309 over fixed averages on Reserve transfer despite losing on interpolation states.

The objective also matters. An expected Huber optimum can differ from the expected return of a skewed reward. At Dispatch stage 2 with `x = s = 1` and action 2, the random reward component has mean 1.04 and Huber optimum 1.05 at threshold 1. In a [post hoc check](../../../measurements/samples.md) (`sensitivity.tsv`), reliable ranking lowered late Huber loss relative to ordinary Huber at the same fixed readout in 387 comparisons. Return fell in 134 of these.

That check also replaces the recorded floating point reset comparisons with integer cross products. Rounding caused 70 extra resets in 5,376 blind budget observations. Three final Huber windows changed, altering 14 interpolation actions. The largest cell correction was +0.00005535. The primary results retain the registered implementation. Use integer comparisons for a new version of this rule.

## Work and Storage

The [CPU worker](history.rs) ran 3,584 fits and 216,760,320 sampled transitions. The shared machine [HW4](../../../measurements/hardware.md) used three worker processes on `x86_64`. Rust 1.101.0 used the [collector flags](collect.py). Ordered collection and compression took 12.90 seconds across four panels. Development verification and selection took another 5.61 seconds. Timing includes contention. No timing comparison is intended.

| Updates | Draws | Online Rows | Target Rows | Probe Rows |
|---:|---:|---:|---:|---:|
| 336 | 30,240 | 10,080 | 260 | 270 |
| 672 | 60,480 | 20,160 | 500 | 270 |

The [costs](../../../measurements/samples.md) (`costs.tsv`) describe each budget alone. One shared fit takes both sets of probes. Target costs include the cache after the final copy. Recovery checks interrupted 70 fits across ten task and panel combinations and seven losses, adding 40 target rows each. Beyond the probes, each budget scores 330 rows in [development](../../../measurements/samples.md) (`development.tsv`) or [validation](../../../measurements/samples.md) (`validation.tsv`) and 1,050 rows on blind seeds. The Q ensemble uses stored predictions for offline scoring.

Serving one model needs 1,816 bytes of parameters and one forward pass per state. Nine need 16,344 bytes and nine passes. The [streaming averages](average.rs) serialize to 1,884 bytes for each fixed rule, 2,214 for stability, and 3,564 for confidence. These counts exclude allocator overhead and temporary buffers. Reliable ranking adds 1,440 bytes of training statistics. The audit retains extra snapshots for independent reconstruction. Snapshot identities depend on the input order in the frozen worker. Bind that order externally when reusing the accumulator.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. From the project root, run ordinary tests offline without records.

```sh
study=crates/bench/compare/compute/history
mkdir -p archives/lab
work=$(mktemp -d archives/lab/history.XXXXXXXX)
python3 -BS "$study/test_review.py"
rustc --edition 2024 --test "$study/history.rs" -o "$work/tests"
"$work/tests"
```

For the original records, set `records` to the directory containing the [six inputs](records.sha256). The primary check verifies the frozen [source manifest](source.sha256), seed commitment, and compressed and uncompressed digests. It reconstructs the controls and metrics without training. The [reader](../../../../../scripts/measurement/rounded.py) uses compensated summation on Python 3.11. The [post hoc check](sensitivity.py) runs separately. Missing records fail both checks.

```sh
python3 -BS -m scripts.measurement.rounded history --records "$records"
python3 -BS "$study/sensitivity.py" --records "$records"
```

For a fresh training run, use an empty directory. The second command permits new machine metadata and requires the original uncompressed prediction digests and tables.

```sh
python3 -BS "$study/collect.py" --records "$work/records" --jobs 3
python3 -BS -m scripts.measurement.rounded history --records "$work/records" --retrained
```
