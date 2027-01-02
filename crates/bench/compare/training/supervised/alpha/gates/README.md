# Why Wide CPU Fits Diverged

**Changing one ReLU derivative brought four of five failures within tolerance at update 129.** A second change resolved the remaining case. In a separate control, changing how JAX computes the Adam bias correction prevented every observed mask difference. All 12 inputs then passed all four checks.

## Scope

The [CPU panel](../README.md) failed on the same five wide inputs under two Rust paths and two completion modes. We replayed all 12 wide inputs once with the CPU plan and step completion, including the seven passing controls. The [protocol](protocol.md) records the prior observations and the pilot. This experiment uses known inputs. It gives no new estimate of the failure rate.

The [collector](collect.py) changes two parts of the JAX calculation independently. It keeps the Rust worker, initial weights, data order, and tolerance fixed.

* **Adam powers.** Native computes the bias correction in JAX. Integer supplies a [precomputed f32 schedule](../../../control_jax.py) using integer powers, following the [Rust calculation](../../../../../../burn/src/_adam.rs). This changes how the correction enters the compiled calculation. It does not isolate one floating-point instruction.
* **ReLU derivatives.** At each update we compare the 128 × 128 active bits from the [CPU plan](../../../../../../burn/bench/supervised/plan.rs) and the [JAX backward pass](../../quality/gates/backward.py). The [single flip](../../quality/gates/probe.py) reverses the first differing JAX derivative at one row and hidden unit. The [full replay](../../quality/gates/residual.py) supplies all 129 Rust masks. Both leave the forward ReLU unchanged.

## Results

With native powers, all five failing inputs had a different ReLU derivative. None of the seven passing inputs did. The first parameter failure occurred on that same update in four cases and one update later in the fifth. Replaying the Rust masks required six edits across 289 original bit differences. At update 129 the largest absolute parameter gap across all inputs fell from 0.00432172 to 1.46031 × 10⁻⁶. With integer powers alone it was 3.72529 × 10⁻⁷. All classification decisions still agreed on the 512 evaluation rows of each input.

* On joint seed 1743101 the first mask difference came at update 37, the first parameter failure at 38, and the only loss failure at 117. Flipping one derivative at update 37 prevented 192 later mask differences in the full replay.
* On joint seed 1743102 the workers first disagreed at update 4, row 103, hidden unit 82. The maximum parameter gap after that update fell from 2.35438 × 10⁻⁵ to 2.53320 × 10⁻⁷ after one flip. At update 129 the gap still reached 0.00175471. The full replay also changed the derivative at update 69, row 22, unit 43. It passed the 33-step check that originally failed and reduced the final gap to 1.01328 × 10⁻⁶. Row and unit indices start at zero.

First Mask and First Parameter give the first steps with a different derivative and a parameter outside tolerance, respectively. Steps start at one. Bits counts differences along the original trajectories. Edits counts differences between the prescribed mask and the decision on the **new** JAX trajectory. One edit can prevent later differences.

Original, One Flip, and Full report the checks at update 129. S, P, and L mark failures in evaluation scores, parameters, and training losses. A dash means the event never occurred or no flip applied.

| Objective | Seed | Powers | First Mask | First Parameter | Bits | Edits | Original | One Flip | Full |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `ce` | 1743101 | Native | 123 | 123 | 1 | 1 | SP | OK | OK |
| `ce` | 1743101 | Integer | - | - | 0 | 0 | OK | - | OK |
| `ce` | 1743102 | Native | - | - | 0 | 0 | OK | - | OK |
| `ce` | 1743102 | Integer | - | - | 0 | 0 | OK | - | OK |
| `ce` | 1743103 | Native | - | - | 0 | 0 | OK | - | OK |
| `ce` | 1743103 | Integer | - | - | 0 | 0 | OK | - | OK |
| `soft` | 1743101 | Native | 120 | 120 | 2 | 1 | SP | OK | OK |
| `soft` | 1743101 | Integer | - | - | 0 | 0 | OK | - | OK |
| `soft` | 1743102 | Native | 87 | 87 | 8 | 1 | SP | OK | OK |
| `soft` | 1743102 | Integer | - | - | 0 | 0 | OK | - | OK |
| `soft` | 1743103 | Native | - | - | 0 | 0 | OK | - | OK |
| `soft` | 1743103 | Integer | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743101 | Native | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743101 | Integer | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743102 | Native | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743102 | Integer | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743103 | Native | - | - | 0 | 0 | OK | - | OK |
| `mse` | 1743103 | Integer | - | - | 0 | 0 | OK | - | OK |
| `joint` | 1743101 | Native | 37 | 38 | 193 | 1 | SPL | OK | OK |
| `joint` | 1743101 | Integer | - | - | 0 | 0 | OK | - | OK |
| `joint` | 1743102 | Native | 4 | 4 | 85 | 2 | SP | SP | OK |
| `joint` | 1743102 | Integer | - | - | 0 | 0 | OK | - | OK |
| `joint` | 1743103 | Native | - | - | 0 | 0 | OK | - | OK |
| `joint` | 1743103 | Integer | - | - | 0 | 0 | OK | - | OK |

## Controls and Limits

These interventions show how small numerical differences can cross the ReLU threshold and change later updates. They do not establish which operation first introduced rounding error. An [earlier experiment](../../quality/gates/residual.md) retained a failure even with identical masks. Our direct evidence covers only the CPU plan with step completion.

For native powers the collector checks the archived loss traces, held-out metrics, and summaries of parameter and score differences at updates 0, 1, 33, and 129. Both process pairs had identical numerical records. The integer run uses the same Rust records. Neither archive stores the full parameter or prediction arrays.

Before using the JAX masks, the observer must reproduce each loss, parameter, Adam moment, and clock bit for bit. Replaying the original JAX masks must also reproduce the original state digest and predictions. The full Rust replay checks every earlier state and all losses through the first change. The single flip checks a control with no change, the preceding checkpoint, and the loss prefix. Both mask interventions use privileged information from Rust. They leave the original verdicts and timing eligibility unchanged.

## Reproduce

The SHA-256 digest of the uncompressed JSONL is `ff7eaa7913c98167fd82c0ac1c2d0f5163f6e574bc83e7496f59db30dc26c41c`. The first line identifies the worker, JAX release, scripts, protocol, and input archive.

Run the [offline verifier](verify.py) with the standard library from the repository root. It checks the [compact evidence](../../../../../measurements/index.md#supervised-alpha) against the [plan archive](../../../../../measurements/index.md#supervised-alpha), including the input identities, masks, intervention summaries, and controls. Repeating the experiment is necessary to check the underlying state and mask bytes.

```sh
dir=crates/bench/compare/training/supervised/alpha/gates
python3 -BS "$dir/verify.py" --readme
python3 -BS "$dir/test_verify.py"
```

For a numerical replay use the [original worker and environment](../README.md#reproduction) with JAX 0.12.1. Adjust the worker path for a shared Cargo target directory. Use a fresh output file. The command checks the exact worker digest and output bytes.

```sh
set -e
ulimit -c 0
dir=crates/bench/compare/training/supervised/alpha/gates
worker=crates/burn/target/release/examples/supervised
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MKL_NUM_THREADS=1
unset XLA_FLAGS
taskset -c 5 nice -n 12 crates/bench/compare/.venv/bin/python3 -B "$dir/collect.py" "$worker" \
    > target/wide-replay.jsonl
python3 -BS "$dir/verify.py" --raw target/wide-replay.jsonl --readme
```
