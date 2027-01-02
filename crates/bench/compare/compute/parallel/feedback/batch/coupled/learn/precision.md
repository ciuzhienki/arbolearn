# Exact Inclusion for Floating Gradients

The [prototype](round.rs) accepts a finite vector of binary64 entries. Supply a positive budget h overall, or separately per sign. In the latter case the total cap is 2h. Reject nonfinite inputs and a light level above the largest finite number. All validation precedes any draw or mutation. When no part needs compression, no randomness is used. A negative zero is left untouched.

## Integer Thresholds

Fix one part, taking absolute values. Each nonzero input is an integer times `2^(a−1074)` with a between 0 and 2045 and at most 53 significant bits. Use the smallest a in the vector as the common exponent. With d nonzeros, a width of

```text
max(a) − min(a) + 53 + ceil(log₂ d)
```

bits suffices for the sum and any individual weight times the number of slots, since a lottery only runs for fewer than d slots. Two 64-bit words usually suffice. The [long path](round/integer.rs) uses 34 words, since even a length with 64 bits needs at most 2,162 bits. The routines add, subtract, shift a bounded coefficient, and draw ranks by rejection. Masking to the bit length of the exclusive upper bound needs at most two attempts in expectation. Both paths consume words low end first. Each sign's leading quantile comes from the [reserved heads](repair.md) so that the first sign's rounding decision cannot shift the second head.

Select and sort only the h largest magnitudes. At each step let W be the remaining total and r the remaining number of slots. Remove the largest y and reserve a slot for it while `r y ≥ W`. The light entries have `r y < W`. Because a lottery started with more entries than slots there is a first such entry in the sorted prefix. For light entries, take consecutive intervals of integer lengths `r y`, in input order. Place r marks at `U+jW`, for U uniform in [0,W) on the integers and j from 0 through r−1. Every interval sees at most one mark and exactly `r y` offsets cover it. The implementation moves a single rank modulo W to avoid forming rW. Setup takes O(d+h log h) work for one sign if d counts all entries scanned, followed by a single linear scan. Scratch space is linear. The constant per arithmetic operation depends on the chosen word width.

### A Rounded Value with the Right Mean

The ideal common light magnitude is W/r in the chosen units. Locate its binary exponent with a length comparison and shift. This gives an output grid spacing of `2^t` units, with t≥0 since the magnitude exceeds every light input. Determine the lower grid point by dividing the high bits by r. The remaining integer residue lies in `[0,r 2^t)`. An independent uniform rank below that residue rounds up. All light hits in the same part share the rounded level. Magnitudes carry their original sign. Therefore each expected output equals the supplied entry exactly under independent uniform words. No probability floor is used.

For adjacent representable values a and b bracketing the true level λ, the additional squared coordinate error is exactly `r(λ−a)(b−λ)` summed across the r hits. This is at most `r(b−a)²/4`. With an exact level it is zero. The total mass of a sign may shift on each call. These guarantees apply to an already computed vector. Earlier score quantization, model derivatives, the random generator and later floating accumulation remain separate issues.

### Frozen Checks

The [test plan](precision-plan.md) covered 5,022 inputs, 463,610 coefficients and 38,853 generator words after reserving both quantiles (32,210 originally). The shorter computation or a no-op served 3,278 inputs, 1,392 took the long path and 352 were rejected. Both CPUs agreed on all 3,909,760 bytes with the [independent calculation](floats.py). Its fractional intervals included events with much less than one chance in 2^64. The [ordinary test](test_floats.py) checks the final one-unit interval at total `2^1574+2^1573+1` without waiting to sample it.

Use the [same compiler and target](../reproduce.md), adding `--arm "$linker"` and using a second destination to cross-compile. Run the second worker on the same stream on HW1. Pass its returned output to the same `--check`. The two builds took 43.56 s on HW4 at 430 MiB peak RSS. Generation and validation took 16.49 s including 0.153 s for the worker. The HW1 transfer and check took 15.95 s, including 0.086 s in the worker. The original run also matched across machines on identical inputs. Two [six-entry checks](test_floats.py) now cover perturbations which previously caused different supports.

```sh
set -eu
d=crates/bench/compare/compute/parallel/feedback/batch/coupled/learn
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/round.XXXXXXXX")
python3 -BS "$d/test_floats.py"
python3 -BS "$d/compile.py" packet "$work/host"
python3 -BS "$d/floats.py" "$work/data"
"$work/host/packet" <"$work/data/jobs" >"$work/result"
python3 -BS "$d/floats.py" "$work/data" --check "$work/result"
(cd "$work" && sha256sum host/sources.sha256 data/jobs result)
```

| Source or Record | SHA-256 |
|---|---|
| Rust input inventory | `532483df1f10e7960f1890f967caee0db921065dbc945fd401c2130634c443ea` |
| Jobs | `58fb278d019eae07e6342438c1c78b2c5dee93163b543fedd465e4da058e84a3` |
| Results | `bc6bf122b41cb1d210162b04d34a237e95b2d4f97eeec2d1702443246e2de8cd` |
