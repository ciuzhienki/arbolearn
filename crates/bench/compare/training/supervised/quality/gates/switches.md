# Checking the Switches in Float32

The [first diagnosis](README.md) used identical f64 dot products on both snapshots. Two failures started before the first sign difference, and one intervention broke a successful run. All three involved seed 404. We checked that seed first, then froze the comparison below for a replay of all 52 runs.

Keep the first [protocol](protocol.md) and replace only the sign comparison. The CPU worker fits the ordinary network and keeps its snapshots and optimizer private. On a separate copy of the snapshot it replaces the output layer with an identity and asks the same Burn model for the positive hidden coordinates of the next batch. The [identity readout](../../../../../../burn/bench/supervised/switches.rs) sends one bit per activation. The [JAX side](probe.py) uses a separate f32 compiled matrix product and bias on the next batch with its own current parameters. A coordinate is active when its value before ReLU is strictly positive.

Require all original checkpoint gaps and hashes to agree before attempting the derivative intervention. Check whether any signs differ in a run that met the tolerance and whether an earlier parameter error remains unexplained. Keep the no-op check, the pre-intervention loss test, and the 129-step check for every case that reaches an intervention. Both probes use new forward evaluations. Neither reads hidden tensors inside the original backward pass.

## Results

The f32 comparison triggered on 17 of the 18 runs that originally failed at 129 updates and on none of the 34 runs that passed. Each trigger had one differing coordinate. The flip brought 15 runs within tolerance. Two still failed, and one failure had no trigger. These are the [same fixtures](../../../../../measurements/index.md#supervised-quality) as in the first diagnosis. Seed 404 motivated the comparison, so the second replay supplies no independent sample.

F and P mean fail and pass at 129. The Missed Failures column counts failures without a flip. The No-Op Checks column counts distinct prefixes per intervention as in the [first replay](README.md#check-the-evidence). The 17 interventions imply 50 such checks because one fell on the last update.

The second table shows every change in location or trigger. Locations give the one-based update followed by the zero-based batch row and hidden unit. Param gives the first parameter failure. SP means both scores and parameters failed. OK means all three checks passed. A dash means no event or intervention.

| Case | Flips | No Flip | Missed Failures | No-Op Checks | F → P | F → F | P → F | P → P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide | 9 | 4 | 1 | 27 | 8 | 1 | 0 | 0 |
| ce-wide-powi | 1 | 12 | 0 | 3 | 1 | 0 | 0 | 0 |
| mse-wide | 5 | 8 | 0 | 14 | 4 | 1 | 0 | 0 |
| mse-wide-powi | 2 | 11 | 0 | 6 | 2 | 0 | 0 | 0 |
| Total | 17 | 35 | 1 | 50 | 15 | 2 | 0 | 0 |

| Case | Seed | Param | Float64 Location | Float32 Location | Original | Float64 Flip | Float32 Flip |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| ce-wide | 404 | 107 | 122 / 113 / 113 | 107 / 33 / 113 | SP | SP | OK |
| mse-wide | 404 | 111 | 117 / 44 / 30 | 111 / 15 / 30 | SP | SP | OK |
| mse-wide-powi | 404 | - | 111 / 15 / 30 | - | OK | SP | - |

### Seed 404

The saved `rust_z` and `jax_z` values still come from the common f64 product. The new `rust_active` and `jax_active` bits decide where to intervene. The two earlier triggers both had an active Burn coordinate and an inactive JAX coordinate.

* **Classification.** The f64 estimates at update 107 were both positive, +1.29e-7 and +2.05e-8. The f32 comparison found a difference 15 updates earlier than the first probe. The maximum parameter gap grew from 1.24e-6 to 1.18e-4 at that update. With the flip it reached only 1.25e-6.
* **Regression.** At update 111 both f64 estimates were negative, −9.26e-10 and −5.35e-7. The f32 comparison found a difference six updates earlier. The gap grew from 9.54e-7 to 9.00e-5. With the flip it stayed at 9.54e-7. The final checks passed even though held-out RMSE rose by 9.32e-7.
* **Regression with integer powers.** At the same update, row, and unit, the first probe found opposite f64 signs. Reversing the derivative broke a passing run. The new probe detected no difference over 129 batches and skipped the intervention. The archive has no individual bits for matching coordinates.

### Remaining Failures

The first parameter failure coincided with the f32 trigger in 16 runs. In classification with integer powers, seed 409 triggered at update 20 and parameters first failed at 21. No parameter failure preceded the new trigger.

* Native classification 410 and native regression 401 kept their original trigger locations. The immediate parameter gaps shrank by factors of 187 and 812 after the flip. By update 129 the gaps reached 0.00242 and 0.000701. Both runs failed on parameters and scores. Classification also failed on training losses.
* Native classification 409 had no trigger in either probe. Its parameters and losses passed. The first score failure at index 2887 exceeded the tolerance by 3.84e-7.

JAX compiled the f32 projection and comparison separately from the training loop. Fusion or rounding can differ inside a compiled update. Burn also ran a new forward pass with a different output layer. Even when the bits disagree and one flip changes the outcome, neither probe identifies the actual two derivative masks during training or the first arithmetic operation that diverged. The search stops at the first difference and cannot rule out later ones.

## Check and Repeat

The [reader](check.py) verifies both archives and both sets of tables. It checks for opposite f32 bits and compares records across probes. The other 49 records match exactly after removing the two new bits. The [second archive](../../../../../measurements/index.md#supervised-quality) retains the same summaries as the first. Replaying the workers is necessary to check the full forward masks and control outputs.

```sh
dir=crates/bench/compare/training/supervised/quality/gates
python3 -BS "$dir/check.py" --readme
```

The second run used the [same environment](README.md#repeat-the-probe) with a new worker. The hashes identify the measured versions. Burn source paths start at the repository root.

```text
64fab9619255fc91d001fce3cf593df19afc5def72924b73eb709edbb0cdabf0  probe.py
e9f9d2867ca60b699ce5cda3f271e6a12d1488f560ed49cd1f51649739662b02  ../seeds.jsonl
dc6378277453f4bbd223caf7acf03d499368a3061a94975ea1727971e2f88f04  ../../jax_peer.py
740febeb6533ed5c26eb118e1b096b206b5299449f60b9575027a65f03ca912a  crates/burn/bench/supervised.rs
6a7efe180697b7538e5caba33a24a4ebf05b31f3f616ab418ef4173fba0f3754  crates/burn/bench/supervised/switches.rs
d7a3752bd9612d2de632d143ff82be7226188bcc7918a39333f7f7fc890b4118  supervised336
ff33d058cb3fb9d64b40ec77d7f7e579644bb66b475e6f9e9e503df80abee9b2  switches.jsonl
```

```sh
set -e
dir=crates/bench/compare/training/supervised/quality/gates
worker="$PWD/supervised336"
py=crates/bench/compare/.venv/bin/python3
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
taskset -c 12 nice -n 13 "$py" -B "$dir/probe.py" "$worker" --switches > replay-f32.jsonl
python3 -BS "$dir/check.py" --readme --raw-switches replay-f32.jsonl
```
