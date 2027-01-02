# Choosing a Source Policy for Direct Transfer

**Falling back to the selected single checkpoint accounted for the entire net reduction in severe losses.** Matching the choice to a training history showed no clear benefit over exchanging choices. Even perfect source rankings can point the wrong way on another task.

The [protocol](protocol.md) held out two panels of seeds. The selector ranked a uniform average of nine parameter vectors, another fixed average, and a single checkpoint. [Source development data](../../../../measurements/samples.md) (`selected.tsv`) fixed the last two. All training and selection evidence came from the source task. Service was a known failure case. Maintenance was new, with a terminal failure penalty.

## Direct Transfer

Each row averages exact return changes over 2,048 paired fits. The column labeled select uses seven independent source batches to rank the three policies by sampled return. Both budgets and targets share training histories. Losses count declines of at least 0.025 against single. Swapping exchanges chosen indices between adjacent fits while keeping each fit's own models.

| Source | Updates | Target | Uniform Minus Single | Select Minus Single | Select Minus Fixed | Select Minus Uniform | Uniform Losses | Select Losses | Swapped Losses |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Dispatch | 336 | Service | +0.00487 | +0.00389 | −0.00100 | −0.00098 | 298 | 177 | 180 |
| Dispatch | 336 | Maintenance | +0.00894 | +0.00599 | −0.00235 | −0.00295 | 6 | 3 | 4 |
| Dispatch | 672 | Service | +0.00349 | +0.00276 | −0.00085 | −0.00073 | 302 | 187 | 184 |
| Dispatch | 672 | Maintenance | +0.00847 | +0.00534 | −0.00248 | −0.00313 | 3 | 1 | 1 |
| Reserve | 336 | Service | −0.01082 | −0.00830 | +0.00142 | +0.00252 | 758 | 538 | 508 |
| Reserve | 336 | Maintenance | −0.01369 | −0.00980 | +0.00128 | +0.00389 | 821 | 548 | 537 |
| Reserve | 672 | Service | −0.01117 | −0.00778 | +0.00307 | +0.00339 | 805 | 539 | 538 |
| Reserve | 672 | Maintenance | −0.01394 | −0.00918 | +0.00397 | +0.00476 | 825 | 557 | 557 |

Four [primary comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) out of 36 passed both the useful gain and risk tests. Uniform and select beat single on Dispatch to Maintenance at both budgets. Select lost to uniform and fixed there.

Nine gains failed the adjusted 1% risk check, which permitted only six severe losses. These included all four Dispatch to Service gains over single. From Reserve, select gained over both averages at 672 updates on both targets and over uniform at 336 on Maintenance. These five comparisons had 213 to 266 severe losses each.

From Reserve, uniform and select had lower means than single in all four target cells. The reverse risk bounds also failed. The [worst declines](../../../../measurements/samples.md) (`cases.tsv`) against single reached 0.17725 for uniform and 0.16779 for select. Keep explicit static choices available. These results do not support a new default.

## Why Fewer Severe Losses Can Mislead

Across eight rows, uniform recorded 3,818 severe losses against single and select recorded 2,550. Falling back to single removed 1,301 losses. Choosing fixed removed 176 and added all 209 new losses, a net increase of 33. The totals reuse fits. In direct comparisons with uniform, select lost at least 0.025 on 1,439 observations and gained at least 0.025 on 1,665.

The [paired tests](../../../../measurements/samples.md) (`mitigation.tsv`) detected reductions in six cells against uniform. Swapping preserved choice frequencies and produced 2,509 losses overall. No exchange test detected an advantage for choosing by the current fit. The smallest adjusted p-value, 0.690, came from Reserve to Service at 336 updates, with 538 losses for select against 508 after swapping. Equivalence remains untested. The two secondary families and the primary family have separate error budgets with no joint guarantee.

A post hoc check illustrates the role of ties. On Reserve to Maintenance at 672 updates, 699 choices of single guaranteed ties. Excluding those choices raises the observed fraction of severe losses from 557/2,048 to 557/1,349. Conditioning on the choice changes the population.

## When Rankings Transfer

Seven independent source batches gave [order agreement](../../../../measurements/samples.md) (`selection.tsv`) of 55.2% to 55.7% with true source rankings. Each fit supplied up to three correlated pairs after excluding ties. In all four source comparisons select lost to uniform by 0.00232 to 0.00487. Rankings and [held-out state comparisons](../../../../measurements/samples.md) (`descriptive.tsv`) are descriptive. On unseen source states select trailed the fixed average by 0.00177 to 0.00445.

- For Dispatch, sampled rankings agreed with the targets in 50.9% to 52.1% of eligible pairs. Using exact source returns raised agreement to 58.4% to 70.2%.
- For Reserve, sampled agreement was 47.3% to 48.7%. Exact source agreement fell to 38.4% to 39.9%. Choosing by exact source return lost 0.00233 to 0.00391 against uniform on the targets.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) separates 30 original states (`start = 0`) from 24 unseen states (`start = 30`). The best of three by target return, an offline upper bound for this choice set, gained 0.00301 to 0.03236 over uniform. Spending the samples on seven extra updates changed uniform returns by −0.00063 to +0.00020. This control shifts checkpoints relative to target copies.

## Selection and Cost

[Development](../../../../measurements/samples.md) (`development.tsv`) used sampled returns. The earlier study used exact returns on fewer development fits, so controls can differ. On [validation](../../../../measurements/samples.md) (`validation.tsv`) the winning estimate exceeded its exact source return by 0.02336 to 0.05486. Validation could not change choices.

The [costs](../../../../measurements/samples.md) (`costs.tsv`) charge the three candidates and select for the same calibration. Each deployed policy requires one forward pass per state.

| Use per Budget | Additional Source Transitions | Additional Forward Rows | Additional Backward Sweeps | Source Policy Backups |
|---|---:|---:|---:|---:|
| Standalone single, fixed, or uniform | 0 | 0 | 0 | 0 |
| Select | 630 | 90 | 0 | 630 |
| Extended training | 630 | 210 | 7 | 0 |
| Development grid | 630 | 480 | 0 | 3,360 |

Select retains 5,448 bytes for three parameter vectors. The [worker](worker.rs) also buffers 15,120 bytes of samples per budget before allocator overhead. On blind fits, `ranking_rows` counts 30 training states per candidate. The 126 `offline_rows` cover 24 unseen states per candidate plus all 54 states for extended training. Both targets reuse those scores.

The [learner](../learn.rs) caches 20 target predictions initially and after every copy, including the last. This totals 260 or 500 rows. Extended training reuses the last cache. Budgets overlap, giving 60,480 training draws and 1,260 calibration draws per fit. Single, fixed, and select share 128 development fits per source, or 7,902,720 draws. Uniform and extended training need no tuning.

Across 4,608 fits the learner made 3,096,576 updates on 278,691,840 transitions. Calibration added 5,806,080 transitions. Validation and blind branches reused calibration samples for 60,928 extra updates.

[Collection](../../../../measurements/samples.md) (`timings.tsv`) ran serially on the shared machine [HW4](../../../../measurements/hardware.md) with Rust 1.101.0 and Python 3.15.3 on Linux `x86_64`. It took 38.49 seconds including startup and compression, plus 1.46 seconds to lock choices. Blind workers spent 25.20 seconds training, 0.246 sampling, 0.096 ranking, and 0.501 extending training. Timings include contention and exclude offline analysis.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. The [source manifest](source.sha256) uses paths relative to the parent study. Ordinary tests work offline without archives.

```sh
study=crates/bench/compare/compute/history/transfer
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/transfer.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c transfer/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_review.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

For complete review set `records` to the directory with the [six archived inputs](records.sha256). Missing or changed inputs cause an error. The [reviewer](review.py) checks all sampled returns, choices, and summary tables without training. It also reconstructs the recorded scores from snapshot weights for the first fit of each panel and source. The [evaluator](values.py) checks every target return by both forward and backward propagation.

```sh
python3 -BS "$study/review.py" --records "$records"
```

Train in an empty directory without the archive. An independent run using Python 3.12 reproduced the uncompressed payloads, controls, and statistical tables exactly. Timings and compression can differ.

```sh
python3 -BS "$study/collect.py" --records "$work/records"
python3 -BS "$study/review.py" --records "$work/records" --retrained
```
