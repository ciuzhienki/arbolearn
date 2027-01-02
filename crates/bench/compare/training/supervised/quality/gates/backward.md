# ReLU Masks in the Backward Pass

The [CPU plan](../plan/README.md) and JAX disagreed on at least one backward mask in 17 of the 18 failures at update 129. All 34 passing runs had identical masks. No observation failed the [protocol](backward-protocol.md). Reversing one JAX derivative brought 15 failures within tolerance. Two still failed, and the last failure had no mask difference.

## Counts and Remaining Failures

Each pair contributes 129 masks of 128 rows by 128 hidden units. The Updates column counts steps with a difference. The Bits column counts differing coordinates. The original trajectories differed at 1,440 of 109,903,872 coordinates across 516 of 6,708 steps. These counts include the integer power controls. F and P mean fail and pass at 129 before and after the flip. The experiment changed the first differing coordinate only.

The second table lists every remaining failure. The first two updates refer to the original mask differences. S, P, and L mark failures in scores, parameters, and training losses. The last three columns give the largest absolute gaps at 129 after the intervention where applicable.

| Case | Updates | Bits | No Flip, Pass | No Flip, Fail | F → P | F → F | P → F | P → P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide | 273 | 649 | 3 | 1 | 8 | 1 | 0 | 0 |
| ce-wide-powi | 32 | 47 | 12 | 0 | 1 | 0 | 0 | 0 |
| mse-wide | 119 | 545 | 8 | 0 | 4 | 1 | 0 | 0 |
| mse-wide-powi | 92 | 199 | 11 | 0 | 2 | 0 | 0 | 0 |
| Total | 516 | 1440 | 34 | 1 | 15 | 2 | 0 | 0 |

| Case | Seed | First Two Updates | Updates | Bits | Checks | Scores | Parameters | Losses |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| ce-wide | 409 | - | 0 | 0 | S | 1.716614e-05 | 1.341105e-06 | 2.264977e-06 |
| ce-wide | 410 | 22, 43 | 57 | 135 | SPL → SPL | 0.004170597 | 0.00241819 | 7.623434e-05 |
| mse-wide | 401 | 7, 26 | 83 | 501 | SPL → SP | 0.0006250739 | 0.0007013343 | 2.767891e-06 |

* **Classification 409.** Every mask matched. Only scores failed. At flat index 2887, row 360 and class 7, the first gap was 7.085502e-6 against a limit of 6.701456e-6. Predictions agreed on all 512 rows.
* **Classification 410.** The first difference occurred at update 22, row 104, unit 52. The flip reduced the immediate parameter gap from 6.13630e-5 to 3.27826e-7. The first loss failure moved from update 86 to 104, where the gap was 4.810095e-5 against a limit of 4.403591e-5. All three checks still failed with identical predicted classes.
* **Regression 401.** The first difference occurred at update 7, row 110, unit 0. The immediate parameter gap fell from 1.33112e-4 to 1.63913e-7. The original loss first failed at 60. After the flip all losses passed, but score index 1 and parameter index 9 still failed at 129.

The archive records later mask differences only for the original trajectories. Classification 41 had 51 differing updates and still passed after one flip. The counts alone cannot explain a remaining failure.

## What the Observer Verified

For each Rust prefix of length 1 through 129, the [observer](backward.py) read the last hidden activations consumed by the dense backward pass. It checked every prefix of training losses against an uninterrupted fit and compared final parameters, scores, and losses. The JAX diagnostic sent the same boolean mask to the callback and the gradient selection. Each of 129 updates had to match an ordinary JAX update byte for byte on parameters, Adam moments, clock, and loss. The observer ran one synchronized step at a time.

The [replay](probe.py) checked all four saved checkpoints against the grouped plan panel. Its 17 flips required 50 prefix checks with an inactive intervention. Each altered fit also had to preserve the preceding prefix and the forward losses through the selected step. This measures local sensitivity using both workers. Matching states and checkpoints cannot establish which masks the original executable used without the observer.

The [earlier f32 probe](switches.md) used separate forward evaluations with the ordinary Burn worker. The new Rust worker and the JAX instrumentation changed. All first locations, active flags, and first parameter failures agreed. The held-out metrics and the score and parameter summaries matched, including after the flips. Training loss summaries at 129 differed in 50 of 52 original pairs and 16 of 17 altered pairs. The earlier probe stopped at the first difference, so comparison of later masks is unavailable.

## Verify and Repeat

The [archive](../../../../../measurements/index.md#supervised-quality) stores a JAX state digest, two full mask digests in Rust and JAX order, and the update and count for each difference. The [reader](verify_backward.py) checks their consistency, the first trigger, the Rust masks shared by each pair of power modes, both quality panels, and both tables. Only a replay can check the individual masks, state bytes, and prefix arrays. The offline command uses the Python standard library.

```sh
dir=crates/bench/compare/training/supervised/quality/gates
python3 -BS "$dir/verify_backward.py" --readme
```

The historical SHA-256 digests identify the protocol, output, and inputs. Burn paths start at the repository root.

```text
3b28f236694134c759d35be914df99586fffcbecfaef77c770d39b42ffd3c7e6  backward-protocol.md
cd4da6f681bbce5e61a8d2c64cd39058802f4e60a31737813cc468f02ad21fac  backward.jsonl
eca41ae5dda7d960e9e62794ad783633835755c05a588947d53bfd444032683a  backward.py
0726c283e894ac3696aa3036b2426d1c3966934fb456c6d97c88ca019c0b7166  probe.py
9659daa49e1656691b80abdfde1d70567284921d68f0848b6779debb0e988615  ../../jax_peer.py
4b5c6106fa83c45b16b0bc0e16ac55a37e2795c2827370ed2bf1ecf8a5c66a62  ../plan/seeds.jsonl
5d0f117288b8b312b365ffbff2ae3f0bf3457969e60a9b5212004e1d48c8d8f7  crates/burn/bench/supervised.rs
5728dc503c642f755aac6f8176c239b0d440a89dd506e3d7ca8701fa0d2664ea  crates/burn/bench/supervised/switches.rs
2f283a5644069c169fdc03377c10d681cc1caa25be22cc77077c79c0854c0a18  crates/burn/bench/supervised/plan.rs
c9ab0404f85c971fb604723c81d20d722f8548dad9e282793e7df8645b515300  crates/burn/bench/supervised/plan/tests.rs
f7bcb8da3d504b9b05e7f21e29d35a116aa28f48c06f18ae2f6f8d3b65efa05e  fit498/supervised
```

Use Bash and the [plan build](../../archive/plan/README.md#verify-and-repeat). The script passes `--cpu-plan --switches` to the Rust executable. The pilot on CPU 6 matched the first row from CPU 4 byte for byte. It contributes no extra sample.

```bash
set -e
dir=crates/bench/compare/training/supervised/quality/gates
worker="$PWD/fit498/supervised"
py=crates/bench/compare/.venv/bin/python3
out=backward-replay
mkdir "$out"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 6 nice -n 13 "$py" -B "$dir/backward.py" "$worker" \
    --case ce-wide --seed 41 > "$out/pilot.jsonl"
replay_backward_cases() {
    local name
    for name in "$1-wide" "$1-wide-powi"
    do
        taskset -c "$2" nice -n 14 "$py" -B "$dir/backward.py" "$worker" \
            --case "$name" > "$out/$name.jsonl"
    done
}
replay_backward_cases ce 4 &
ce=$!
replay_backward_cases mse 6 &
mse=$!
status=0
wait "$ce" || status=1
wait "$mse" || status=1
test "$status" = 0
python3 -BS "$dir/verify_backward.py" --readme --pilot "$out/pilot.jsonl" \
    --raw "$out"/{ce-wide,ce-wide-powi,mse-wide,mse-wide-powi}.jsonl
```

The [full sequence replay](residual.md) investigates the three remaining failures.
