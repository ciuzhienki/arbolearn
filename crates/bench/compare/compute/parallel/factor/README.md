# Generate Once and Improve Several Ways

This [mechanism test](protocol.md) separates the expensive observations from four computations on a finite graph. The [generators](generation.md) write the graph. The [Python oracle](reference.py) and the [packed Rust worker](packed.md) agree on a [mathematical contract](semantics.md). No solver asks for another prediction. A generator that changes future actions in response to a backup still needs feedback. Freezing a graph after adaptive search cannot reproduce the observations of a different adaptive policy.

## What Replays Exactly

On the same supported graph, state values follow from previously completed levels. Each state has a separate action reduction and policy calculation. This gives one dependency step per level, with parallel work across states and roots. A processor may need many instructions or several kernels within a step. A chain of 64 transitions still needs 64 successive continuations.

The [examples](fixtures.py) distinguish three uses of the result.

| Case | Root Result | Interpretation |
| --- | --- | --- |
| Two complete paths, separate occurrences | Hard Q = (0, 1) | Continue along the observed actions |
| Same paths with a shared Markov state | Hard Q = (1, 1) | Both prefixes can use the better continuation. Enumeration agrees for each of the four rules |
| Same observations, reward depends on the first move | True hard Q = (0, 1) | Pooling would choose the first action by mistake |
| Allocated binary tree, 1,003 credits, reverse KL | 1.956299888 | Agrees with the binary formula in the [recursive comparison](../recursive/README.md) |
| Same tree, hard improvement | 1.994017946 | Each internal prediction still has a vote |
| Complete binary model, hard improvement | 2 | Full support with no votes gives the optimal value |

A deterministic two-step identity does not justify pooling latent states by a matching prediction. An empirical graph in a stochastic model has uncertain transition weights. New combinations of sampled actions can also change the estimator. Shared inputs do not imply shared action scores when child policies differ.

## Numerical Check

The [checker](verify.py) compares 20 graphs containing 301 states, 387 actions, and 452 outcomes. It checks 4,300 numeric entries and 2,408 local indices including leaf markers. The release build on x86-64 changed no index. The largest absolute policy error was 1.12 × 10⁻¹⁶ or less. The largest value or score error divided by the larger of one and the absolute reference value was below 3.34 × 10⁻¹⁶. These are public synthetic cases. The checks include both the small winning prior and the opposite extreme scores that exposed defects during implementation.

From the repository root, run the following commands with Python 3.11 or later. The ordinary [parallel checks](../../../../../../scripts/test/parallel) also run the comparison offline.

```sh
d=crates/bench/compare/compute/parallel/factor
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/factor.XXXXXXXX")
rustc --edition=2024 -Dwarnings -O "$d/packed.rs" -o "$w/packed"
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/verify.py" --worker "$w/packed"
python3 -BS "$d/boundaries.py" --worker "$w/packed"
```

## Corrections from Review

An independent check exposed a decision reversal. Write u for the smallest positive binary64 number. With weights (3u, 2), Q = (744, 0), and unit penalty, rounding a normalized prior to 2u before taking its logarithm gave the first action about 0.563 under forward KL. Retaining the scaled logarithm gives about 0.49135 and selects the second action. The normalized probability itself can still differ from exact rounding by u. Another case with equal chances of rewards ±2⁶⁰ and a common continuation of one returned zero until the reduction kept separate terms.

The [additional cases](boundaries.py) exercise eight public graphs, each with four separate rule requests. Both implementations reject five requests outside the positive mass domain. The other 27 agree on 108 local indices and 170 numeric entries within tolerance. The largest scaled value error is below 2.04 × 10⁻¹⁴ and the largest probability error below 1.01 × 10⁻¹⁴. These are targeted regressions after review. Keep the original 20 cases separate.

**Use the packed solver as an experimental reference within the tested range.** Later [independent reductions](../terms/README.md) found three wrong hard choices and one rejected finite result. Even splitting 0.1 into three outcomes of the same value can break a tie. The numerical checks above cannot guarantee identical decisions.

The [parallel evaluation](../levels/README.md) compares a level schedule with the packed solver. The [CPU reuse study](../reuse/README.md) measures what remains to share after all rules already use the same cached predictions. Keep a single-rule comparison for applications that need just one policy.
