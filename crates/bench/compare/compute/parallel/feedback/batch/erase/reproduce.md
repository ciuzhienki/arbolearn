# Replay the Order Estimator

**Review the public results.** From the repository root, run `python3 -EsB scripts/data fetch --group feedback-erase` once. Then run `python3 -BS scripts/measurements.py run --group feedback-erase -- python3 -BS crates/bench/compare/published.py feedback-erase`. The [metrics reader](metrics.py) checks the planning stream and the [independent reader](audit.py) decodes the records separately. Both recompute error and timing comparisons from saved observations with the Python standard library. This review needs no Rust build.

**Repeat the CPU experiment.** With that group cached, use the Python example that reads `data/catalog.json` in the [measurement guide](../../../../../../measurements/README.md#review-the-current-studies). In the recipe selector replace `feedback-learn` with `feedback-erase`. The [catalog](../../../../../../../../data/catalog.json) recipe prints the scratch directory, builds the Rust worker, and runs the error and clock jobs on one pinned CPU. It uses the seven packed panels in `legacy` with `error.seed` and `clock.seed`. The [comparison](compare.py) checks menus, jobs, selected slots, and gradient vectors against the published records. Clock readings can differ. Follow [Board Replay](#board-replay) for a second host and a fresh paired timing analysis.

Both public procedures use `bench/measurements/records/feedback-erase` directly. Neither needs `$history`. The group includes the paired CPU measurements. It omits the original engine, raw teacher sessions, teacher model, and separate [arithmetic study](#arithmetic).

Run the [ordinary tests](test_erase.py) with `python3 -BS test_erase.py` in this directory. The [enumeration](checks.md) uses `python3 -BS validate.py`. Both use only the Python standard library. The manual checks below use a fresh [isolated source copy](../coupled/learn/games/reproduce.md#source-copy). Run its setup block in Bash and keep `$p`, `$erase`, and `$pack` in the same shell.

## Open the Commitments

To use the public panels in the manual checks, run `python3 -EsB scripts/data extract --group feedback-erase "$p/inputs"`. Replace only the `material.py` line below with `cp -R "$p/inputs/bench/measurements/records/feedback-erase/legacy" "$legacy"`. Any verified copy of the same seven `panel-*.bin` files also works as `legacy`.

For the original collection procedure, maintainers can run the block as printed with `history` pointing to the seven [historical groups](../coupled/learn/games/history.sha256). The [optional reconstruction](../coupled/learn/games/reproduce.md#source-copy) uses `compute-gradients` and `test-data` to recover those inputs.

Use an empty directory. The [protocol](numeric.md) hashes each 32-byte value before expansion. Python 3.15.3 and rustc 1.101.0 were used on HW4.

```sh
base="$p/order"
mkdir "$base"
legacy="$base/legacy"
python3 -BS "$pack/material.py" legacy "$history" "$legacy"
python3 -BS - "$base" <<'PY'
import sys
from pathlib import Path
seeds = {
    "pilot": "28400d0d7b27199df7b129cb46ea300a729509bdc6062c225e46e27d5454e930",
    "audit": "ba59a23e9e78bbf12745c5b65e59d9d0f21a7f93f849a7d68aecb4fa8c725935",
    "error": "e5ea85e02d9a513853e018cdde8d910a4254c2778dc245c04888f8ab6b295f46",
    "clock": "810bcd8badba96a2baab09d26e01883c8939a423a21b1077ffc3b93d66a2d938",
}
for name, value in seeds.items():
    with (Path(sys.argv[1]) / (name + ".seed")).open("xb") as f:
        f.write(bytes.fromhex(value))
PY
```

### Arithmetic

This separate check generates rational inputs on the CPU. Skip to [Board Replay](#board-replay) to repeat only the published board comparisons.

```sh
rustc --edition=2024 -Dwarnings -O -Coverflow-checks=yes "$erase/numbers.rs" -o "$base/numbers"
for stage in pilot audit; do
    python3 -BS "$erase/input.py" "$stage" "$base/$stage"
    "$base/numbers" < "$base/$stage/jobs" > "$base/$stage/x86"
done
```

For audit we substituted `python3 -B "$erase/accelerate.py" audit "$base/audit"` for the input command using gmpy2 2.3.2 and GMP 6.3.0 for the same rational operations. Use a native HW1 build of `numbers` or add `--target aarch64-unknown-linux-gnu -Clinker="$linker" -Clinker-flavor=gcc` to the rustc invocation with a suitable cross linker. Run both input streams again on that machine and return each binary result as `$base/$stage/arm`. Then run

```sh
for stage in pilot audit; do
    python3 -BS "$erase/precision.py" "$stage" "$base/$stage" "$base/$stage/x86" "$base/$stage/arm"
done
```

### Board Replay

For fresh paired timings, start from [the commitments](#open-the-commitments) in a new scratch directory. Use a single pinned CPU on each host.

```sh
python3 -BS "$erase/build.py" "$base/bin"
for kind in error clock; do
    dir="$base/$kind"
    python3 -BS "$erase/work.py" "$kind" "$legacy" "$dir"
    "$base/bin/experiment" "$dir/menus" < "$dir/jobs" > "$dir/records"
done
mkdir -p "$base/clock-arm/records"
```

For the HW1 clock use the same `build.py` in a different directory with `--arm "$linker"`, or build natively. Repeat the clock command on HW1 with identical `menus` and `jobs`. Return the output as `$base/clock-arm/records/data`. The study used a single pinned CPU for each timed worker. The original build reused the learner `rlib` through `--existing`. A fresh build checks the same source list.

```sh
python3 -BS "$erase/metrics.py" "$legacy" "$base" > "$base/metrics.json"
python3 -BS "$erase/audit.py" "$base" > "$base/independent.txt"
```

The first calculation checks the original planning stream. The [second](audit.py) independently parses the bytes and recomputes the comparisons. All files below use SHA-256. Times in the last three records are specific to one run.

```text
d786f78cbc957b3f7b900bc37fee763839501803dabba53535fc6a13628e5f71  bin/inputs.sha256
8896b8874add76fcb49535ec9a646fb8183ecf423e831b751eb7cc65b18530e0  audit/jobs
1b48308d9cb24039198ce612d6eceb9eb51a9df5e5f725a0dc738202b42ef747  audit/answers
3e6f438b3d46e67a1e7ed8960e835bb5c7211ba5de8d6388f8e025974d8a3c91  audit/x86
3e6f438b3d46e67a1e7ed8960e835bb5c7211ba5de8d6388f8e025974d8a3c91  audit/arm
95e311e822230844f16ae1d1ec064ef97b93ba7ae88fc395fe0cdc512f0de658  error/menus
eca8c1339304b221b75acc81898ad10d08bd4c1aa7b79163436c51d548e0e065  error/jobs
666012ff00f2598b0d7babe718bb31c8534c862f992dce55417738db1dd29e6e  clock/jobs
1af94b7312781ce641aa5e96b43580e953439e83c2b2acdc7806cc669bb3edf5  error/records
9f8338d9d5097ecec20afd2b80ead492eb4be5313ce17de494002a5a7e453a1b  clock/records
aee6abf902c5c3da3866ddc46544f3318cf5f8419925e0e351660bc224ee18e6  clock-arm/records/data
```

### Resources

Rational input generation took 429.73 s for pilot and 393.72 s for audit with peak RSS 25,716 and 34,944 KiB. A borrow error stopped the first experimental worker build before measurement. Repair and compilation for both targets took 8.05 s. No variant was picked using the final clocks. Creating the two board streams took 2.43 s and the error worker 9.53 s with 7,828 KiB peak RSS. Each stream used a 2,107,872-byte menu file. Clock processes including startup, parsing, the two warm-up jobs, all timed blocks, and output took 1.96 s on HW4 and 1.11 s on HW1 with peaks of 7,792 and 8,124 KiB. The remote launch and transfer envelope was 27.92 s. Startup was not timed separately. The two analyses took 97.28 s and 42.59 s with peaks of 58,352 and 53,736 KiB. These are table replays. Teacher acquisition is a [separate cost](../coupled/learn/games/results.md).
