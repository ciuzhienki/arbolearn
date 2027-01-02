# Adam Arithmetic and Trajectory Agreement

Ordinary Burn and the Burn graph produced identical f32 bits in all 36 pairs for every recorded field. Within JAX, only **15 of 36** pairs stayed within tolerance when we supplied [integer-power corrections](schedule.py) in place of native powers. These comparisons reuse the same synthetic data and initial weights as the [A16 study](../README.md).

Using integer powers in JAX raised agreement with the Burn graph from **16 to 26 of 36**. Both classifiers passed on every seed. All ten remaining failures were in wide regression. Seeds 8301 and 8305 recovered, but 8302 became a new failure. Its first loss outside tolerance came just before update 683. The change also moves the calculation of the corrections outside the compiled scan. This [diagnostic](protocol.md) cannot isolate rounding in a single operation or justify a new timing comparison.

## Paired Results

The left side of each comparison appears first in this list.

- **Original** compares the Burn graph with native JAX.
- **Burn** compares the Burn graph with ordinary Burn updates.
- **JAX** compares JAX with integer powers to native JAX.
- **Shared** compares the Burn graph with JAX using integer powers.

Each step counts pairs out of 12 that met the [original tolerances](../protocol.md) through that step for every loss, weight, Adam slot, and validation score recorded so far. Exact counts bitwise matches over the whole run. Gain / Loss counts pairs that passed only with shared arithmetic or only in the original comparison. Max Weight Gap covers all checkpoints and seeds.

Quality change is the final left minus right difference in accuracy for classification or mean absolute error for regression. The mean and standard error include all 12 paired differences, including numerical failures.

| Case | Comparison | 33 | 129 | 1089 | 1090 | Exact | Gain / Loss | Max Weight Gap | Quality Change ± SE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | Original | 12 | 10 | 4 | 4 | 0 | - | 0.02131 | -0.000326 ± 0.000219 |
| ce-odd | Burn | 12 | 12 | 12 | 12 | 12 | - | 0 | +0.000000 ± 0.000000 |
| ce-odd | JAX | 12 | 10 | 4 | 4 | 0 | - | 0.02131 | -0.000326 ± 0.000219 |
| ce-odd | Shared | 12 | 12 | 12 | 12 | 0 | 8 / 0 | 2.913e-06 | +0.000000 ± 0.000000 |
| mse-wide | Original | 10 | 7 | 1 | 1 | 0 | - | 0.11 | +0.000015 ± 0.000027 |
| mse-wide | Burn | 12 | 12 | 12 | 12 | 12 | - | 0 | +0.000000 ± 0.000000 |
| mse-wide | JAX | 11 | 6 | 0 | 0 | 0 | - | 0.1109 | +0.000004 ± 0.000043 |
| mse-wide | Shared | 11 | 9 | 2 | 2 | 0 | 2 / 1 | 0.07677 | +0.000011 ± 0.000024 |
| soft-tiny | Original | 12 | 12 | 11 | 11 | 0 | - | 5.403e-05 | +0.000000 ± 0.000000 |
| soft-tiny | Burn | 12 | 12 | 12 | 12 | 12 | - | 0 | +0.000000 ± 0.000000 |
| soft-tiny | JAX | 12 | 12 | 11 | 11 | 0 | - | 5.415e-05 | +0.000000 ± 0.000000 |
| soft-tiny | Shared | 12 | 12 | 12 | 12 | 0 | 1 / 0 | 5.96e-07 | +0.000000 ± 0.000000 |

## Verify and Reproduce

The [archive](../../../../../../../../measurements/index.md#cubecl-optimizer) has uncompressed SHA-256 `cb99942d102ac46371dc36c8a5c4a6bf02d5e09eaee51b99feaab87fea25ea26`. Replay uses the original [reference archive](../../../../../../../../measurements/index.md#cubecl-optimizer) and the Python standard library. The separate CPU test needs the optional JAX environment and checks all 1,090 losses and the final state against one uninterrupted scan between the ordinary steps.

```sh
d=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/jax/arithmetic
py=crates/bench/compare/.venv/bin/python3
python3 -BS "$d/compare.py" --readme
JAX_PLATFORMS=cpu "$py" -B "$d/test_schedule.py"
```

To repeat the controls on an idle A16, set `worker` to the [Rust test executable](../../../README.md) and put the original raw reports and fixtures under `$raw/primary`. Start with an empty output location. The reviewer checks every original report against its archived digest. A new timed run needs its own reference archive.

```sh
set -eu
c="$raw/controls"
mkdir "$c"
cp "$d/protocol.sha256" "$c"
sha256sum "$worker" | cut -d' ' -f1 > "$c/worker"
sha256sum "$d/schedule.py" | cut -d' ' -f1 > "$c/peer"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false
export JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
for input in "$raw"/primary/*-fixture.json; do
    id=$(basename "$input" -fixture.json)
    MCTS_CASE=${id%-*} MCTS_SEED=${id##*-} MCTS_TEST_CUDA=1 \
      MCTS_MODE=ordinary MCTS_REPORT="$c/$id-ordinary.json" \
      "$worker" --ignored --exact supervised::tests::labelled::timing::publication --test-threads=1
    "$py" -B "$d/schedule.py" < "$input" > "$c/$id-powi.json"
done
"$py" -B "$d/compare.py" --raw "$raw" --directory "$raw/result" --create
```
