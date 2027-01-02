# One ReLU Derivative at a Time

In the [original panel](../README.md), 18 of 52 wide runs failed at 129 updates. The [probe](probe.py) found a difference in reconstructed ReLU activity in 17 of those failures and one passing run. Reversing a single JAX derivative made 13 failures pass, left four failures and turned the passing run into a failure. The [protocol](protocol.md) uses both models to choose the intervention retrospectively. It measures sensitivity and gives no training rule.

The [f32 follow-up](switches.md) selected earlier updates in two runs and skipped the flip in a third. All three used seed 404. The tables below preserve the original f64 results.

## What Changed

Before each update, the probe evaluated the hidden inputs for the next batch with the same f64 calculation on both exported f32 models. It stopped searching at the first difference in `z > 0`. Each such batch had one differing coordinate. Neither reconstruction reveals which side of zero either worker actually used in f32. The intervention inverted the JAX derivative at that coordinate for that update, keeping the forward calculation intact.

Each case uses seeds 41 and 401 through 412. CE trains a classifier and MSE trains a regressor. The `powi` cases use integer powers for JAX Adam corrections. F and P mean fail and pass at update 129. Arrows compare the original run with the intervention. Only the 18 flips have paired outcomes. The Missed Failures column counts original failures among the 34 runs without a reconstructed difference.

The second table includes every flip and every original failure. Sign and Param give the first update with a reconstructed difference and the first with a parameter outside tolerance. Before and After give the largest absolute Burn versus JAX parameter gap around the Sign update. Flip gives that same maximum just after the altered update. S, P and L flag failures in scores, parameters, and training losses at 129. OK means all three passed.

Held-out differences subtract the original JAX metric from the altered JAX metric on the same 512 rows. Classification reports cross entropy and accuracy. Regression reports root mean square and mean absolute error. The Labels column counts predictions that disagree with Burn. A dash marks a missing event or an inapplicable comparison.

| Case | Flips | No Flip | Missed Failures | No-Op Checks | F → P | F → F | P → F | P → P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide | 9 | 4 | 1 | 27 | 7 | 2 | 0 | 0 |
| ce-wide-powi | 1 | 12 | 0 | 3 | 1 | 0 | 0 | 0 |
| mse-wide | 5 | 8 | 0 | 14 | 3 | 2 | 0 | 0 |
| mse-wide-powi | 3 | 10 | 0 | 9 | 2 | 0 | 1 | 0 |
| Total | 18 | 34 | 1 | 53 | 13 | 4 | 1 | 0 |

| Case | Seed | Sign | Param | Before | After | Flip | At 129 | ΔCE or ΔRMSE | ΔAccuracy or ΔMAE | Labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| ce-wide | 41 | 41 | 41 | 5.66e-07 | 6.44e-05 | 5.66e-07 | SPL → OK | -5.89e-05 | +0 | 2 → 0 |
| ce-wide | 401 | 67 | 67 | 8.64e-07 | 5.61e-05 | 8.64e-07 | SPL → OK | -3.741e-05 | +0 | 0 → 0 |
| ce-wide | 403 | 38 | 38 | 6.26e-07 | 0.000107 | 6.56e-07 | SPL → OK | -7.437e-06 | +0.001953 | 1 → 0 |
| ce-wide | 404 | 122 | 107 | 0.000936 | 0.000967 | 0.000959 | SP → SP | -6.744e-07 | +0 | 0 → 0 |
| ce-wide | 405 | 44 | 44 | 6.85e-07 | 1.71e-05 | 7.15e-07 | SP → OK | -1.344e-06 | +0 | 0 → 0 |
| ce-wide | 406 | 81 | 81 | 9.24e-07 | 0.000124 | 9.54e-07 | SP → OK | +5.537e-06 | +0 | 0 → 0 |
| ce-wide | 407 | 54 | 54 | 7.15e-07 | 9.74e-05 | 7.15e-07 | SPL → OK | +7.248e-05 | +0 | 0 → 0 |
| ce-wide | 408 | 76 | 76 | 8.34e-07 | 9.79e-05 | 8.34e-07 | SPL → OK | +1.076e-07 | +0 | 0 → 0 |
| ce-wide | 409 | - | - | - | - | - | S | - | - | - |
| ce-wide | 410 | 22 | 22 | 2.98e-07 | 6.14e-05 | 3.28e-07 | SPL → SPL | +5.822e-05 | +0 | 0 → 0 |
| ce-wide-powi | 409 | 20 | 21 | 1.94e-07 | 8.82e-06 | 2.01e-07 | SPL → OK | +0.0001002 | +0 | 0 → 0 |
| mse-wide | 401 | 7 | 7 | 1.49e-07 | 0.000133 | 1.64e-07 | SPL → SP | +1.951e-05 | +2.078e-05 | - |
| mse-wide | 402 | 129 | 129 | 1.16e-06 | 2.17e-05 | 1.19e-06 | SP → OK | +1.205e-07 | +8.712e-08 | - |
| mse-wide | 403 | 87 | 87 | 6.85e-07 | 6.75e-05 | 6.85e-07 | SP → OK | -2.211e-06 | -2.377e-06 | - |
| mse-wide | 404 | 117 | 111 | 0.000419 | 0.000444 | 0.000465 | SP → SP | -1.185e-06 | -1.253e-06 | - |
| mse-wide | 409 | 80 | 80 | 5.96e-07 | 3.62e-05 | 6.11e-07 | SPL → OK | +3.953e-06 | +4.533e-06 | - |
| mse-wide-powi | 402 | 36 | 36 | 1.19e-07 | 6.36e-05 | 1.15e-07 | SPL → OK | +4.252e-06 | +8.437e-07 | - |
| mse-wide-powi | 404 | 111 | - | 8.94e-08 | 8.94e-08 | 8.98e-05 | OK → SP | -9.338e-07 | +5.72e-07 | - |
| mse-wide-powi | 409 | 37 | 37 | 1.42e-07 | 2.28e-05 | 1.42e-07 | SPL → OK | +5.696e-06 | +9.276e-06 | - |

## Limits of the Intervention

* Sign and Param coincide for 14 flips. The parameter gap grew by a factor of 18.6 to 893 in one update. In native classification 410 and native regression 401, the flip reduced the immediate gap by factors of 187 and 812. Both still failed at 129. In regression 401, the loss check passed after the flip but RMSE rose by 1.951e-5.
* For native seed 404, parameters failed 15 updates before Sign in classification and six before Sign in regression. Both still failed. For integer classification 409, parameters first failed one update after Sign. The flip brought the final run within tolerance while increasing cross entropy by 0.0001002 with the same predicted classes.
* Integer regression 404 passed originally. At update 111, row 15, unit 30, the reconstruction gave −9.26e-10 for Burn and +1.65e-8 for JAX. The gap stayed at 8.94e-8 through that update. The flip raised it to 8.98e-5. The final parameter gap reached 0.001606 even though RMSE fell slightly.
* Native classification 409 had no reconstructed difference and no parameter failure. Only scores failed. At flat index 2887, the gap was 7.09e-6 against a limit of 6.70e-6. Both workers predicted the same classes. Conversely, the two label differences on native classification 41 disappeared after the flip with no change in accuracy. Seed 403 gained one correct prediction.

## Check the Evidence

The [archive](../../../../../measurements/index.md#supervised-quality) preserves the 52 output lines. The [reader](check.py) joins the [original records](../../../../../measurements/index.md#supervised-quality) by case, seed, and fixture in panel order. It checks positions, signs, and verdicts and applies the [original f32 comparison](../../archive/_audit.py) to retained mismatches before deriving both tables. Run from the repository root with only the Python standard library.

```sh
dir=crates/bench/compare/training/supervised/quality/gates
python3 -BS "$dir/check.py" --readme
```

The probe replayed prefixes 0 through 129. It checked the original gaps and worker digests at 0, 1, 33, and 129. For each flip at update `s`, a control outside the run had to reproduce the original JAX parameters, scores, and loss traces at each distinct prefix in `{s - 1, s, 129}`. That gives 53 checks because one flip fell on the last update. The altered worker also had to agree at the preceding prefix and preserve the losses through `s`. The counts follow from the probe and the saved steps. The archive omits prefix arrays and control outputs. Checking those values or the earliest divergence independently requires replay.

## Repeat the Probe

Use the [comparison environment and worker](../README.md#repeat-the-panel). The run used the same `supervised267` executable. The JAX peer gained a diagnostic hook after the original panel. The hashes below identify the inputs and output of this run. Keep a fresh replay separate.

```text
451276f7c884ebc0a5d539a4b482c204dc5ade2e12550f4526b51313717e6132  probe.py
f118ab41addede1b6dda4b3fad9771e4d979aef76d792bd5053ac7af0cee7682  protocol.md
e9f9d2867ca60b699ce5cda3f271e6a12d1488f560ed49cd1f51649739662b02  ../seeds.jsonl
dc6378277453f4bbd223caf7acf03d499368a3061a94975ea1727971e2f88f04  ../../jax_peer.py
8cbe086b364c9e1da8e466064d87380d85c184bb84a793c112cdfe6e0fd09d17  supervised267
892c78a434369a2497c9ada9ed2d7ead083059f421ae296b44f230582121e5b9  first.jsonl
```

```sh
set -e
dir=crates/bench/compare/training/supervised/quality/gates
worker="$PWD/supervised267"
py=crates/bench/compare/.venv/bin/python3
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
taskset -c 12 nice -n 13 "$py" -B "$dir/probe.py" "$worker" > replay.jsonl
python3 -BS "$dir/check.py" --readme --raw replay.jsonl
```
