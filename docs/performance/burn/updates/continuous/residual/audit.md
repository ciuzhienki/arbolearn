# Where the Residual Fits Diverge

On the 32-update record, both `heads91` workers reported **identical losses at updates 5 and 6**. The largest parameter difference still grew from 0.00000691 after four updates to 0.0000402 after six. Each loss describes the parameters **before** the update. The [checkpoints](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) compare the weights **after** it.

## Match the Two Ways of Running a Fit

The [timing protocol](README.md#repeatability-and-agreement) reads the history once at the end. The [trace driver](../../../../../../crates/bench/compare/python/othello_fit/trace_student.py) reads every group on a separate run outside the timer. It preserves the live parameters, both moments and the position in the Adam schedule. A fresh worker runs each implementation. Only the paired errors and endpoint fingerprints go into the report.

For `matched80`, `shared84`, and `heads91`, the hash of the entire loss vector and the hash of the final weights matched **each worker's own** last timed fit in all 56 pairs. The digests use little-endian single-precision bytes. The first two builds also agreed within each implementation. The [time series](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) gives one row per group. Only the endpoint has a complete parameter fingerprint. `same_weights` compares error summaries, including individual layers.

We also changed the group size to one for the three longer fits in `shared84` and `heads91`. Within each build, all six sets of endpoint digests, fourteen common weight summaries, and eleven common probes agreed with the original grouping. Changing the group size can change compilation and synchronization. The exporter records whether results agree when grouping changes.

## Test the Effect of a ReLU Derivative

Use the saved Rust parameters A and the JAX parameters B from step `t` on the *same next batch*, for update `t + 1`. The [probe](../../../../../../crates/bench/compare/training/audits/activation.py) uses one JAX implementation for both sets of weights. It records a Boolean for each positive input to a ReLU. Then it recomputes the gradient four times in one compiled program. Each weight vector keeps its own forward computation and receives either its own derivative mask or the other mask. Losses and forward masks must remain unchanged. The gradient norms use double precision on the host.

In the [probe table](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual), `delta_l2` compares the two natural gradients. `common_a_l2` applies A's mask at both weight vectors. `switch_a_l2` holds A's weights fixed and changes only the mask. The B columns repeat the intervention in the opposite direction. Both `control` columns compare the original derivative with an explicit copy of its mask. Every control difference was zero.

## The First Large Gradient Difference in `heads91`

On the 32-update record, eight mask changes inside the first block at update 4 had little effect. A **single change** in that same layer at update 5 coincided with a much larger gradient difference. Holding either mask fixed across the two parameter vectors reduced the difference from 0.000750 to about 0.0000122. The largest weight difference rose from 0.00000691 to 0.0000228 after that update. At update 6 the single mask change came after the first residual addition.

| Update | Mask Changes | Gradient Difference | Common A | Common B | Switch at A | Switch at B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 1.2359e-05 | 1.2355e-05 | 1.2357e-05 | 2.6989e-07 | 3.1594e-07 |
| 5 | 1 | 0.00074979 | 1.2174e-05 | 1.2171e-05 | 0.00074971 | 0.00074971 |
| 6 | 1 | 0.0025668 | 4.2328e-05 | 4.2335e-05 | 0.0025664 | 0.0025664 |
| 28 | 1445 | 0.1389 | 0.033325 | 0.033309 | 0.13506 | 0.13523 |
| 32 | 1904 | 0.11954 | 0.044158 | 0.044154 | 0.11097 | 0.11098 |

Counting each probe once, the masks differed at 19,223 of 20,316,160 sites across updates 2 through 32. Three changes involved an exact zero. The other schedules had no changes. The loss difference peaked at 0.000946 before update 28 and fell to 0.00000191 before update 32. The largest final weight difference was still 0.00182. These weights led to the same direct policy choices on the 64 held-out positions.

## Earlier Observations in `shared84`

At the same point in `shared84`, the largest parameter difference rose from 0.00000687 to 0.0000384 at update 5 while both workers again reported identical losses for that update.

| Update | Mask Changes | Gradient Difference | Common A | Common B | Switch at A | Switch at B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 14 | 0.00001587 | 0.00001588 | 0.00001587 | 0.00000030 | 0.00000034 |
| 5 | 1 | 0.006470 | 0.00001384 | 0.00001383 | 0.006470 | 0.006470 |
| 9 | 65 | 0.03778 | 0.002311 | 0.002311 | 0.03772 | 0.03773 |
| 17 | 503 | 0.08919 | 0.01564 | 0.01564 | 0.08826 | 0.08825 |
| 25 | 1359 | 0.1439 | 0.05310 | 0.05307 | 0.1338 | 0.1338 |
| 32 | 2121 | 0.1387 | 0.05123 | 0.05123 | 0.1288 | 0.1290 |

Each `shared84` row covers 655,360 sites on the 32-update record. At update 4 all 14 changes occurred inside the first block. At update 5 a single change after the first residual addition had a much larger effect. Counting sign changes alone misses their influence on the objective. By update 32 forcing a common mask left a substantial difference. The norms need not add.

Counting each update once for `shared84`, 22,317 of 20,316,160 sites differed on the longest record. Five involved exactly zero on one side. The 2-, 12- and 18-update records had no differences in 49,152, 2,162,688 and 2,263,040 sites respectively. None of the held-out actions differed across implementations in the paired fits.

## Interpretation

Each probe tests local sensitivity at two saved points. The reference evaluation cannot recover the exact masks used inside Burn, isolate the first arithmetic discrepancy, or replay counterfactual Adam moments. The four fixed records also cannot establish policy quality across independent training seeds.

## Reproduce the Check

Use the [build and fit commands](reproduce.md#build-the-gpu-worker) with the same executable and training records for timing and traces. When checking historical sources, restore the [`shared84` probe interface](source-replay.md#before-the-relu-audit) after timing. Run with the deterministic XLA setting. The following commands assume `pair_args` from the timing helper and a matching `pairs.csv` from the [table exporter](export.py). The first pass uses exactly the group size of the timed fit. The optional single-step pass measures the effect of a different compilation boundary.

```bash
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
traces="$out/traces-$label"
mkdir "$traces"
for spec in 2-1 12-3 18-3 32-8
do
  n=${spec%-*}
  k=${spec#*-}
  command=(python3 -B "$bench/python/othello_fit/trace_student.py" "$bin" "$out/stu$n.json")
  probe=()
  if [[ "$label" != matched80 ]]; then probe+=(--relu); fi
  "${command[@]}" --group "$k" "${probe[@]}" --paired "$out/pairs-$label-$n" \
    > "$traces/fit-$spec.json"
  if [[ "$k" != 1 && "$label" != matched80 ]]; then
    "${command[@]}" --group 1 --relu > "$traces/one-$n.json"
  fi
done
python3 -BS "$report/test_audit.py"
python3 -BS "$report/audit.py" --traces "$label" "$traces" "${pair_args[@]}" \
  --index "$out/tables/pairs.csv" --out "$out/tables" --write
```

To check the archived tables byte for byte, point the following variables at the three sets of trace and timing reports. The [archived index](../../../../../../crates/bench/measurements/samples.md) (`pairs.csv`) identifies the measured binaries. A current rebuild needs its own index.

```bash
python3 -BS "$report/audit.py" \
  --traces matched80 "$drift83" --pairs matched80 "$pa83" \
  --traces shared84 "$drift85" --pairs shared84 "$pa84" \
  --traces heads91 "$drift91" --pairs heads91 "$pa91"
```
