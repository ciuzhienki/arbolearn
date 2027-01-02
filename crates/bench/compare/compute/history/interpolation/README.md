# Choosing Parameter Averages From Training Samples

**Interpolating the empirical Q table beat the selector in all four comparisons.** Choosing an average from training samples sometimes beat exchanging choices between fits. None of the eight tests established a useful gain over a tuned fixed average or uniform averaging. Keep the neural selector experimental.

The [protocol](protocol.md) asked whether the data already used for training can choose an average that helps on unseen states. In both tasks, training covers all 90 state and action pairs on a five-point grid. The 24 test states lie halfway between adjacent grid points. Each run holds the context fixed through three stages. The test covers interpolation within the same dynamics. The tasks and grid were known, and only the two new seed panels were blind.

## Before Training

The [screen](../../../../measurements/samples.md) (`screen.tsv`) used the original development and validation panels. Each task supplied 32 pairs of adjacent fits. We counted how often choosing by empirical return changed true return on the **training** grid by more than 0.0005 in either direction. Between 22 and 28 pairs passed the fixed and uniform comparison per cell. Between 22 and 25 passed the exchange comparison. Every count cleared the minimum of six, so both new panels proceeded.

At each budget the [worker](worker.rs) selects among seven streaming parameter averages. It sums observed rewards and counts observed successors across all training sweeps. Backward induction ranks the seven greedy policies on those 30 training states. Ties favor the [fixed winner](../../../../measurements/samples.md) (`../selected.tsv`) from the original development panel. Reusing the same samples for training and ranking can bias this ordering. The selector gets no extra draws or test outcomes.

## Unseen States

Each row gives the selector's exact mean return over 24 test starts and 2,048 fits, followed by paired changes against each alternative. Each of the three stages has equal weight. The comparisons can differ for play that always starts at stage one. The table baseline maximizes empirical return on the training grid and averages adjacent Q rows before choosing an action at each midpoint. Exchange swaps the [chosen indices](../../../../measurements/samples.md) (`selection.tsv`) between adjacent fits while keeping the receiving fit's parameters.

| Task | Updates | Select | Minus Fixed | Minus Uniform | Minus Exchange | Minus Table |
|---|---:|---:|---:|---:|---:|---:|
| Dispatch | 336 | 0.79333 | +0.000001 | −0.000281 | +0.001046 | −0.004420 |
| Dispatch | 672 | 0.79620 | +0.000554 | +0.000027 | +0.001431 | −0.004625 |
| Reserve | 336 | 0.29655 | +0.000245 | +0.000223 | +0.000757 | −0.004798 |
| Reserve | 672 | 0.29852 | +0.000229 | −0.000148 | +0.000794 | −0.004877 |

The [16 adjusted tests](../../../../measurements/samples.md) (`contrasts.tsv`) require both normal and bootstrap intervals to clear 0.0005, positive changes on both panels, and a severe loss upper bound below 1%. A severe loss costs at least 0.025. Practical parity requires both intervals inside ±0.0005 and both risk bounds below 1%. Mean intervals use adjacent pairs within panels. Normal and bootstrap coverage is approximate. The family error allocation splits 5% equally between means and binomial risk limits.

- Six of eight comparisons with fixed and uniform met practical parity. Dispatch remained unresolved against uniform at 336 and fixed at 672. At 336, the lower endpoint against uniform reached −0.000661, so a loss larger than the practical margin remains plausible. Against fixed at 672, the mean cleared the margin, but the adjusted lower endpoint was only 0.000240.
- The advantage over exchange passed on Dispatch at 336 and Reserve at 672. On Reserve at 336, the normal lower endpoint of 0.000496 narrowly missed the margin. On Dispatch at 672, two severe losses in separate pairs put the risk upper bound at 1.120%. Exchange couples fits, so this bound counts pairs with any severe loss among 1,024 pairs. Only one severe pair could pass. All other comparisons count individual fits.
- The table beat selection on both panels in every cell. The selector incurred 30, 20, 1, and 0 severe losses against it in row order. The table incurred none in the reverse direction, with a 0.349% upper bound in each cell. The [worst decline](../../../../measurements/samples.md) (`cases.tsv`) for selection was 0.04085 on Dispatch at 672.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports one-step regret under optimal continuation, ordering agreement, optimal hits, gap errors, and the return gap to the optimal policy. The table still left 0.00245 to 0.00662 of possible return. It relies on dense sampling, known context order, and fixed dynamics within a context. Here, the midpoints lie on two smooth tasks. If an action has high value at both ends of an interval and low value in the middle, interpolation can favor the wrong action. Sparse observations and unfamiliar dynamics remain untested.

The selector weighted all five training contexts equally. The four test midpoints draw on each interior point twice and each endpoint once. Weighting the training scores by this frequency could change the chosen average. The exchange control asks whether it helps to match a choice to its training run. The fixed and uniform comparisons measure whether the choice improves on a simpler procedure.

The [budget comparison](../../../../measurements/samples.md) (`budget.tsv`) is descriptive. Selection at 336 trailed fixed at 672 by 0.00231 on Dispatch and 0.00174 on Reserve. Both budgets used the same training stream.

## Cost

Across 4,096 fits the [learner](../learn.rs) made 2,752,512 updates from 247,726,080 transitions. All neural comparisons shared seven averages and 210 selection rows per budget. Evaluating all seven candidates added 168 offline rows per budget. Each deployed neural policy uses one forward pass per state.

The [standalone estimates](../../../../measurements/samples.md) (`costs.tsv`) separate sampling, learning, table construction, averaging, selection, planning, and prediction. Fixed and uniform can omit the empirical table and probes. Relative to fixed, selection added 119 to 120 microseconds per fit at 336 and 197 to 199 at 672. The empirical policy uses 90 backups and two row lookups per test state. Inference averaged 5.5 to 6.2 nanoseconds per state for the table and about 98 for selection, measured over batches of 24 states with greedy decisions. The table timing uses known array indices. It excludes the cost of finding adjacent contexts. Neural methods ran in a fixed order, so small timing differences can reflect order. The per-fit costs exclude earlier tuning on development and validation data.

| Method | Retained Bytes during Fitting | Deployed Bytes |
|---|---:|---:|
| Fixed or uniform | 9,800 | 1,816 |
| Select | 22,136 | 1,816 |
| Table | 2,160 | 720 |

These counts cover model arrays, Adam moments, the target and cache, active averages, and the aligned sample and Q tables for a single budget. They exclude metadata, temporary arrays, allocator overhead, and archival witnesses. The experiment shares one sample table across budgets and keeps both sets of averages. The original development and validation panels supplied 32 Huber fits per task each. Uniform and the empirical policy need no tuning.

Serial collection took 35.76 seconds on the shared machine [HW4](../../../../measurements/hardware.md) running Linux, Rust 1.101.0, and Python 3.15.3. This includes process startup and compression. Component timings exclude serialization and include timer overhead and contention. The short and long rows overlap. Summing these components before inference gives 0.35 to 0.71 milliseconds for the table and 3.30 to 6.57 milliseconds for the selector.

## Reproduce

Use Python 3.11 or later and Rust 1.91 or later. Ordinary tests and both source checks work offline.

```sh
study=crates/bench/compare/compute/history/interpolation
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/interpolation.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c interpolation/screen.sha256)
(cd "$study/.." && sha256sum --quiet -c interpolation/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_screen.py"
python3 -BS "$study/test_verify.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

For complete review, set `history` to the original history records directory and `records` to the directory with the [three new files](records.sha256). Missing or changed data fail verification. The first command uses only development and validation. The second checks every new training table against independently replayed samples, recomputes rankings, checks midpoint actions, and reproduces the summaries. When Rust is available, [replay.rs](replay.rs) accelerates counting. Otherwise Python performs the entire replay. The first fit for each panel and task also includes checkpoint weights for direct averaging and forward checks.

```sh
python3 -BS "$study/screen.py" --history "$history"
python3 -BS "$study/verify.py" --records "$records"
```

To retrain without archives, use a fresh directory. Training reconstructs the original development and validation panels, checks the controls and screen, then fits both new panels. To reuse archived development and validation records, add `--history "$history"` to the first command.

```sh
python3 -BS "$study/train.py" --records "$work/records"
python3 -BS "$study/verify.py" --records "$work/records" --retrained
```

An isolated copy of the source and committed inputs reproduced the development and validation controls, the [uncompressed payload hashes](../../../../measurements/samples.md) (`payload.tsv`), and all statistical tables under Python 3.12. Retraining checks allow compression and timings to differ.
