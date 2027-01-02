# Verify the Constant-Score Limit

[Protocol](../flat-plan.md), [correction](../flat-repair.md), [proof](flat.md). All inputs are exact and deliberate. No sampling intervals or claims of generalization from a grid.

* [Coin enumeration](../overlap.py) checked 275 lengths and score settings, including both deterministic extremes. Differences from the overlap formula were zero. Conditioning the moments on the first ticket checks the geometric sums by a recursion. Omitting the shared contribution failed on all 15 interior settings.
* [Full matrices](../flat.py) enumerated 11,800 orders in 125 menus. The probability and gradient on every subset event matched the linearized set transform. A gradient derivative maps the direction δ to a vector. Its Gram matrix averaged under the ticket law, minus the Gram matrix of the average, gives the centered risk in every direction. Subtract consecutive matrices in order of zero, set, discovery order, raw process, projection bound, and final bound. Each annihilates constant shifts. Fix the last coordinate to zero. All 4,125 nonempty principal minors of the resulting differences were nonnegative. The largest ratios of traces to the final bound were 0.999945, 0.999960, and 0.999995 for set, order, and raw respectively, rounded up. Traces are descriptive. The principal minors check all directions.
* [Finite perturbations](../flat_limits.py) on the three-label menu compared the two ordered kernels and both set orientations at `2^−28` and `2^−40`. Divide each gradient by the perturbation, then compare against the derivative. For sets compare probability times gradient. Each maximum component error fell by more than 100 times on every setting. At the smaller scale the largest gaps were below 4.55e−5 for both order calculations and 1.02e−13 for both set calculations. Small-probability orders and floors near one can magnify the coefficient. The finite tests do not give a uniform remainder bound.
* On the [diffuse example](flat.md#sharpness-and-limitations) the analytic lower bound at one trillion labels was above 99.9% of the sharp constant for all five floors. No trillion-element allocation is needed. At unequal student scores a binary calculation gave 1.32934 times the **smaller** constant from this local result. It leaves the larger general conjecture open.

The first matrix run failed at the 101st case. Its simplified projection omitted a prior term. It predicted negative conditional variance on two axes of a skewed menu. The [regression](../test_single.py) keeps this example and the independent three-label computation of the projection. The new checker recomputes the projection directly from conditional expectations and also checks its simplified expression. No change to the original estimator was needed.

Run on HW4 from the repository root in a fresh scratch directory with standard Python. To audit the original raw evidence set `raw` to the private single-list directory containing `flat/`. The checksum list also includes the first failed run and the first checker.

```bash
set -euo pipefail
d="$PWD/crates/bench/compare/compute/parallel/feedback/batch/single"
out=$(mktemp -d)
python3 -BS "$d/test_single.py"
python3 -BS "$d/overlap.py" > "$out/overlap"
python3 -BS "$d/flat.py" > "$out/matrices-repair"
python3 -BS "$d/flat_limits.py" > "$out/limits"
if [[ -n ${raw:-} ]]; then
    (cd "$raw" && sha256sum -c "$d/flat.sha256")
    for name in overlap matrices-repair limits; do
        cmp "$raw/flat/$name" "$out/$name"
    done
fi
```

Coin enumeration took 1.89 s. The first matrix check stopped at 13.46 s. The finite perturbation check took 1.15 s. The corrected matrix run plus both byte checks took 17.97 s on one CPU with less than 20 MiB peak RSS. The [commitment](../flat-plan.md) SHA-256 was `c65395779cd168e44bd71af412f6ce292045ac61ae7c7726086cf036e3eb3bc2`.
