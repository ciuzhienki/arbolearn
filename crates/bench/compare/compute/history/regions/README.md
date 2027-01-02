# Selecting an Average Across a Missing Region

**Both table methods beat the selector in every task and budget.** Selection had one useful gain over uniform averaging and one over exchanged choices. No comparison established a useful gain over the tuned fixed average. Keep the selector experimental.

The [protocol](protocol.md) holds out the open interval from 1/4 to 3/4 throughout training and selection. All methods receive the same samples at five anchors. Each task has a nonlinear response. Recovery rewards successful retries. Throughput trades additional production against the cost of reduced availability.

The fixed control comes from [development](../../../../measurements/samples.md) (`development.tsv`) on Recovery. [Validation](../../../../measurements/samples.md) (`validation.tsv`) uses separate Recovery fits with no retuning. Both panels cover only observed anchors. Throughput has no development or validation fits. Before freezing the protocol we used its known response law to choose 16 midpoints for both tasks. Four midpoints would miss one interval where the optimal action changes. Each blind task trains its own models from scratch. The transfer concerns the selection rule and [fixed indices](../../../../measurements/samples.md) (`selected.tsv`).

## Results

Each cell uses 2,048 paired fits across two independent panels. The first numeric result is the selector's exact discounted return averaged over 96 unseen starts per fit. The remaining columns give its paired differences. Local interpolates empirical optimal Q between the two neighboring anchors. Quadratic fits each action value using all five anchors. Exchange swaps selected indices between adjacent fits while keeping the receiving fit's parameters.

| Task | Updates | Select | Minus Fixed | Minus Uniform | Minus Exchange | Minus Local | Minus Quadratic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recovery | 336 | 0.98461 | −0.000043 | +0.000394 | +0.000637 | −0.007740 | −0.007062 |
| Recovery | 672 | 0.98749 | +0.000371 | +0.000371 | +0.001035 | −0.008058 | −0.007235 |
| Throughput | 336 | 0.02211 | +0.000286 | +0.001322 | +0.000520 | −0.008373 | −0.009650 |
| Throughput | 672 | 0.02632 | +0.000496 | +0.000496 | +0.000552 | −0.005858 | −0.006980 |

Source development chose the last seven checkpoints at 336 and uniform at 672. The two identical comparison columns at 672 leave 18 distinct comparisons. They share data, and we kept the adjustment for [all 20 tests](../../../../measurements/samples.md) (`contrasts.tsv`). Inference conditions on those development decisions. A useful gain requires both adjusted lower limits above 0.0005, positive means in both panels, and an adjusted severe loss upper bound below 1%. A severe loss costs at least 0.025 in mean return over 96 starts in a fit. A large loss at one state can disappear in this mean. This is close to a typical Throughput return and a much smaller fraction of a Recovery return.

- On Throughput at 336, selection beat uniform by 0.001322. The lower of the normal and bootstrap endpoints was 0.001006. Against the source winner the lower endpoint fell to 0.000028. Most of the gain over uniform was already available from that fixed choice. A post hoc comparison shows that the last five checkpoints averaged 0.022180, slightly above selection at 0.022110.
- On Recovery at 672, selection beat exchange by 0.001035 with a lower endpoint of 0.000699. [Matching and differing supports](../../../../measurements/samples.md) (`exchange.tsv`) both showed positive means in all four cells. These subgroup means are descriptive. Exchange uses pairs as independent risk units. The other comparisons use individual fits.
- Both table controls won all four comparisons against selection. Neither incurred any severe loss against selection, with adjusted upper limits of 0.360% per comparison. Selection incurred 18 to 123 severe losses per comparison in the other direction. The [worst decline](../../../../measurements/samples.md) (`cases.tsv`) was 0.05545 against quadratic on Throughput at 336.

The remaining ten tests gave one practical parity result against fixed on Recovery at 336 and nine unresolved results, including repeated comparisons. In all nine the adjusted lower limits were positive but fell short of 0.0005. To recommend selection across tasks we required all 12 comparisons against fixed, uniform, and exchange to show useful gains. Only two did. Even the parity result included three severe declines, with a worst loss of 0.02881. Against exchange on Throughput at 336, two severe pairs put the risk upper limit at 1.146%. The lower limits for the mean also missed the margin there.

The following checks are descriptive. Starting at stage zero alone preserved the table advantages in every cell. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) also shows lower regret, better action ordering, more optimal hits, and smaller top-gap errors for both tables in all four cells. Local had the higher mean on Recovery, and quadratic on Throughput. Their head-to-head ordering is descriptive.

## Interpretation

Each fit has a private [layout](task.rs). The extra anchor falls at 1/8 or 7/8. A worker installs this layout before constructing the online model and initial target cache. Training draws sample only the 30 observed states. Context stays fixed throughout an episode, so every successor has the same anchor. Only blind workers produce scores in the missing region.

The selector reuses the same training transitions that fitted the model. Its [estimated training returns](../../../../measurements/samples.md) (`selection.tsv`) exceeded exact training returns by 0.00166 to 0.00846 on average. This optimism was larger than for the fixed winner in each cell. Training uses double precision to choose successor actions. Selection and deployment round neural scores to single precision. No top-action ties occurred after rounding on the blind training probes or held-out predictions.

Consider the worst pair as a diagnostic. In Throughput panel B, fit 673 at 336 updates, the last two checkpoints scored 0.18698 on training samples against 0.18274 for the last seven. Exact returns on those same observed starts reversed the order to 0.18015 against 0.18604. Across the gap, the chosen policy returned −0.02295, the last seven returned 0.02144, and quadratic returned 0.03250. Here the selection error was already visible on the observed states.

The two tasks have smooth dynamics. Observations outside the gap cannot identify an arbitrary change inside it. For example, a reward penalty confined to the gap would change test returns while leaving every training observation unchanged. The internal blind tests fresh seeds on these known laws.

## Cost

The [four panels](../../../../measurements/samples.md) (`panels.tsv`) used 4,224 fits, 2,838,528 updates, and 255,467,520 sampled transitions. Development and validation each cost 64 source fits or 3,870,720 transitions. Fixed and select share the development choice. Uniform and both table controls need no tuning.

The matched neural comparison charged seven averages and 210 probe rows per budget. Offline scoring added 672 neural rows per blind fit and budget. Each deployed neural method uses one forward pass. In the [standalone estimates](../../../../measurements/samples.md) (`costs.tsv`), selection added 143 to 170 microseconds over fixed at 336 updates and 234 to 276 at 672. Table planning uses 90 action backups with no neural training.

| Method | Retained Bytes during Fitting | Deployed Bytes | Mean Nanoseconds per State |
|---|---:|---:|---:|
| Fixed | 9,800 | 1,816 | 106 to 127 |
| Uniform | 9,800 | 1,816 | 106 to 127 |
| Select | 22,136 | 1,816 | 106 to 133 |
| Local | 2,160 | 288 | 9 to 10 |
| Quadratic | 2,592 | 432 | 8 to 18 |

The byte counts cover retained numeric arrays for a single budget. They exclude scratch space, metadata, and archival witnesses. Local needs only the 36 scores at its two neighboring anchors for deployment inside this gap. The worker times the lookup from the complete table. Quadratic retains 54 coefficients.

Two workers collected all panels in 23.50 seconds on the shared machine [HW4](../../../../measurements/hardware.md) running Linux, Rust 1.101.0, and Python 3.15.3. Checking development and locking the choice took another 0.50 seconds. The worker rotates neural inference order across fits, then measures local and quadratic in that order. Per-state times average batches of 96 greedy decisions and include contention and timer overhead. Quadratic reached 17.73 nanoseconds on Recovery at 672. The stored totals cannot recover timing percentiles. Component times exclude serialization. Budgets share samples and updates, so the 672 totals include the first 336.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. Ordinary checks require no measurements or network access.

```sh
study=crates/bench/compare/compute/history/regions
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/regions.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c regions/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_regions.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

Set `records` to the directory containing the [six archived inputs](records.sha256). [Full review](results.py) fails on missing or changed inputs. It needs no prior study archive. The [independent counter](../interpolation/replay.rs) accelerates replay when Rust is available. Python can count all draws directly. Review reconstructs every training table, control choice, empirical ranking, and summary. It checks the quadratic regression using integer determinants and evaluates each policy by both forward propagation and backward induction. For the first fit of every task and panel it also reconstructs the averages and neural scores from checkpoint weights.

```sh
python3 -BS "$study/results.py" --records "$records"
```

To reproduce the worst-pair diagnostic after review, print the index, sampled and exact training returns, and test return. Indices 3, 6, and 8 identify the last two checkpoints, the last seven checkpoints, and quadratic respectively. The selector never ranked the table controls.

```sh
python3 -BS - "$study" "$records" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import experiment as study
import results
seed = study.roots(study.HERE / "seeds.tsv")["b"]
for job, budget, row in study.read(Path(sys.argv[2]), "b", seed, (6, 0)):
    if (job.task, job.index, budget) == ("throughput", 673, 336):
        chosen, exact, sample, _, forecasts = row
        for i in (chosen, 6, 8):
            test = results.score(job.task, forecasts[i])[0]
            print(i, sample[i] if i < 7 else None, exact[i] if i < 7 else None, test)
        break
else:
    raise ValueError("missing pair")
PY
```

To train from source without any archives, use a fresh directory. The [collector](train.py) builds the worker, locks the development choice, and joins all processes before advancing to each new panel. Review of rebuilt data allows compression and timings to differ.

```sh
python3 -BS "$study/train.py" --records "$work/records"
python3 -BS "$study/results.py" --records "$work/records" --retrained
```

An isolated copy of the [source inputs](source.sha256) and [seeds](../../../../measurements/samples.md) (`seeds.tsv`) reproduced the [four uncompressed payload hashes](../../../../measurements/samples.md) (`payload.tsv`), selected controls, and statistical tables under Python 3.12.
