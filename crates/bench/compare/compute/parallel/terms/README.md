# Checking One Weighted Action

[The independent checker](terms.py) computes a single action value from the original outcome rows and fixed binary64 child values. It keeps all supplied weights until the final division. Use it to audit a finite graph or to supply a score for a separate reference calculation. It makes no changes to the [packed solver](../factor/packed.md).

## Decision Failures

The [replay](replay.py) uses two actions with equal prior weights. A has a fixed payoff. Each B outcome supplies a weight, a reward, a discount, and a successor. The [whole-graph reference](../factor/reference.py) uses rational arithmetic. Its B scores agree with the independent checker for all four rules in the five menus.

| Menu | A | Reference B | Packed B | Reference Hard Choice | Packed Hard Choice |
| --- | ---: | ---: | ---: | --- | --- |
| Split | 0.1 | 0.1 | 0.10000000000000002 | A | B |
| Offset | 2 | 1 | 129 | A | B |
| Base | −64 | 0 | 0 | B | B |
| Neighbor | −64 | −127.99999999999999 | 0 | A | B |
| Mean | 1e308 | 1.2e308 | Rejected | B | Rejected |

**Split.** A pays 0.1 once. B pays the same binary64 value on three equally weighted outcomes. Rounding their sum before dividing by three creates a gap of one representable step. The hard rule should keep the first tie. At penalty `2⁻⁵⁶`, the spurious gap divided by the penalty is one. The forward probability of B rises from 0.5 to about 0.731059.

**Offset.** For weights 1 and 5, rewards `5 × 2⁶⁰` and `−2⁶⁰` cancel. Both continuations pay one. Scaling by the largest weight and normalizing leaves a residual reward of 64 even with exact multiplication of the stored probabilities. Rounding the products increases it to 128. Adding the continuation gives 129. Compensated summation cannot recover information lost in these earlier operations.

**Base and neighbor.** B has rewards `7 × 2⁶⁰` and `−2⁶⁰`, with no continuation. Change weights `(1, 7)` to `(1, 7 + 2⁻⁵⁰)`. The second score becomes `−1024 / (8 + 2⁻⁵⁰)`. The binary64 reciprocals of the two larger weights coincide, so scaling each pair by its maximum already produces identical arrays. The correct actions differ. Any method using only those arrays and the same rewards and continuations must fail on at least one menu.

**Mean.** With equal weights, one return is `1.2e308 + 1.2e308` and the other is zero. The first return overflows individually. The mean is finite. The Python reference rounds the action score after reduction and accepts this graph. Removing the zero outcome puts the action score itself outside the finite range and both Python implementations raise `OverflowError`.

## Calculation and Cost

Call `score(rows, values)` with raw `(w, r, d, j)` records and an indexed sequence of child values. The caller provides a valid [graph structure](../factor/semantics.md), including forward links and leaf restrictions. Use finite binary64 numbers or integers converted to that format. The checker validates each local weight, discount, and successor. It rejects an empty action.

Write `U = 2¹⁰⁷⁴`. Every finite binary64 number is an integer multiple of `1/U`. Scale the four input numbers by U exactly to get integers W, R, D, and V. The unrounded score is

```text
Σ W (R U + D V) / (U² Σ W).
```

The checker accumulates both sums as Python integers. It rejects a smallest mass satisfying `2 U min(W) ≤ Σ W`, since its normalized probability would round to zero, including the midpoint tie. Like the rational reference it treats the signs of exact zero as equal. Only the final integer ratio is converted back to a float. This local calculation gives no guarantee on prior normalization, KL probabilities, or rounding across a graph.

Each outcome requires four conversions, two integer products, three additions, shifts, and checks. For n outcomes, a scaled input has at most 2,098 magnitude bits and the discount has magnitude at most U. The numerator and denominator need at most `5,271 + ceil(log₂ n)` and `4,246 + ceil(log₂ n)` magnitude bits respectively. There is one final division per action. These are arithmetic bounds. No latency comparison was run.

For integration, retain the original rows or store another eight bytes per outcome for raw weights if keeping normalized weights. Recompute affected ancestors after any child value changes. Retrying failures alone misses the silent wrong choices. Even a single rounded product can hide a small continuation, as the [tests](test_terms.py) demonstrate. The tests also distinguish `10 / 1e308`, about 4.49 times the smallest normal binary64 number, from the subnormal `1 / 1e308`.

## Reproduce

Run these commands from the repository root. The replay expects the packed source with SHA-256 `4ac390e8a2c3e500693a0113a9317cc1bc61a6e9b6a87bc4aef5a338c1ba170d`. A later correction should change the replay expectations.

```sh
p=crates/bench/compare/compute/parallel
python3 -BS "$p/terms/test_terms.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/terms.XXXXXXXX")
rustc --edition=2024 -Dwarnings -O "$p/factor/packed.rs" -o "$w/packed"
python3 -BS "$p/terms/replay.py" --worker "$w/packed"
```
