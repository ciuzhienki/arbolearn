# Recursive Monte Carlo Tree Search on a CPU

[rmcts.py](rmcts.py) checks two traversals of the same deterministic game tree. It follows Algorithms 1 through 3 and Appendix B of the
[ICML 2026 paper by Howard and Frankston](https://proceedings.mlr.press/v306/howard26a.html).
The [earlier preprint](https://arxiv.org/abs/2601.01301v2) numbers the recursion 2 and leaves the meaning of a restricted prior less explicit. We use the conference paper's Algorithm 8 for that step.

Run from the repository root with Python 3.11 or later and its standard library. The [tests](test_rmcts.py) use tiny trees and deterministic inputs. These checks measure neither throughput nor playing strength.

```sh
python3 -BS crates/bench/compare/compute/parallel/recursive/test_rmcts.py
python3 -BS crates/bench/compare/compute/parallel/recursive/tie.py
```

## Search and Accounting

Call `recursive(roots, n, c, describe=..., step=..., infer=..., offset=...)` or `batched` with the same arguments. Give each root `n >= 1` credits and use a positive exploration constant `c` in reward units. [The tie example](tie.py) supplies all four callbacks.

* `describe(s)` returns the active player (+1 or −1), terminal score or `None`, and distinct legal action indices. Only terminals have no legal actions. Every value, including a terminal score, uses the active player's perspective. `step(s, a)` returns a successor. Negate the child value exactly when the player changes.
* `infer(tuple_of_states)` returns one pair of full action weights and value per state in input order. Use deterministic, batch-independent rows. Weights must be finite and nonnegative, with positive total on legal actions. Illegal entries are masked. Legal actions with zero weight receive no visits. The full-support assumption in Appendix D then fails.
* `offset(lane, path)` supplies one shared offset `x` in `[0, 1)` per expanded node. The lane is the zero-based root index and the path is a tuple of action indices. For random experiments give each occurrence its own uniform draw keyed by this pair. Consuming a single stream in visit order can change the tree when switching traversals.

Each call returns `(results, cost)`. A result holds the root value, policy, allocated action counts, and signed Q estimates. Missing Q entries are `None`. `action` selects the first maximum by index, a local readout. Terminal roots return empty vectors and no action. A one-credit root returns its legalized prior and value as in the
[authors' Python wrapper](https://github.com/bhoward73/rmcts/blob/69753dab928ef44af924a4b50d756cc2c31a6654/src/python/RMCTS.py#L48-L66).

The recursive traversal evaluates one row per call. The layered traversal keeps a fixed cohort, gathers each depth, then backs up children before parents in reverse array order. Optional `batch_size` splits each depth into smaller calls with no padding. Repeated states remain distinct. `cost.batches` records actual row counts per call. `rows` and `calls` are their sum and length.

Both traversals are for small trees. A single forced line can require `n` calls even with batching. The recursive version keeps one Python frame per level. Callers and helpers also use frames, so `RecursionError` can occur at a depth below the interpreter's recursion limit. The layered version avoids that stack limit. Both keep full tuple keys for reproducible offsets. A forced line with `n` nodes retains `n(n − 1)/2` action references across those paths at its deepest point. Path storage and copying therefore cost `O(n²)` in this case. Limiting the inference batch size does not bound this cost.

Each nonterminal uses one inference row. A terminal consumes its entire allocation without inference. Optional `max_depth` is a local extension with root depth zero. A nonterminal cutoff returns the prior after one row and records the balance as `unused`. Parent counts still describe the original allocation. A terminal takes precedence over the cutoff. The tests check both conservation laws across the cohort.

```text
rows + terminal_credits + unused = len(roots) * n
rows + terminal_nodes = len(roots) + edges
```

## Allocation and Backup

With `N > 1` credits, set `D = N − 1`. In increasing action-index order let `tᵢ` be `D` times the cumulative legal prior through action `i`. `assign(weights, D, x)` counts points `x + k` in `[tᵢ₋₁, tᵢ)` by differencing `ceil(tᵢ − x)`. Rational arithmetic preserves the supplied binary floats, integers, or fractions exactly. For two equal weights, `D = 1` and `x = 1/2`, only the second action receives a credit.

Restrict to actions receiving credits and normalize their weights again to obtain `p`. Other actions get exactly zero posterior mass. `posterior(q, weights, D, c)` takes only this positive support and solves

```text
maximize   Σ πᵢ Qᵢ − λ KL(p || π)       λ = c / √D
subject to Σ πᵢ = 1
```

Strict concavity gives the unique solution. All marginal utilities `Qᵢ + λ pᵢ / πᵢ` must equal a common `u`. Put `d = (u − max Q) / λ` and `gᵢ = (max Q − Qᵢ) / λ`. Then `Σ pᵢ / (d + gᵢ)` decreases to one between the total prior mass of the actions with the highest Q and 1. We use extra decimal precision for small masses. The [authors' C solver](https://github.com/bhoward73/rmcts/blob/69753dab928ef44af924a4b50d756cc2c31a6654/src/c/RMCTS.c#L81-L165) uses floating-point allocation and Newton updates. The tests check that marginal utilities agree, compare the solution with the closed form for two actions, and track changes in the objective.

For fewer than `2^63` finite binary64 weights the smallest positive prior exceeds `2^-2161`. Geometric bisection thus needs at most 12 steps to bring the bracket ratio down to at most two. At least 84 steps remain for ordinary bisection. In exact arithmetic this bounds the relative bracket width by `2^-84`. The solver rejects a mass residual above `1e-20` before normalization.

The upper bracket endpoint gives a lower bound on each probability. To preserve support, the solver raises `ArithmeticError` if any such bound is at most `2^-1075 × (1 + 1e-20)`, allowing for the mass residual at the binary64 midpoint between zero and the smallest positive number. With equal weights, unit Q gap and `λ = 2^-1074`, the weaker action receives `λ / (1 + λ + √(1 + λ²)) < 2^-1075`. Normalization alone can push the approximation across that midpoint. The tests check both adjacent gaps and a separate case with a weight ratio of `2^-2096`.

The node value is `(v₀ + D Σ πᵢ Qᵢ) / N`. In the paper's Section 5 example, the child value is 1.973791735 using unrounded probabilities, the root value is 1.956299888 and the right action has mass 0.984042325. The tree uses two inference rows and 1,001 terminal credits.

The second normalization can change the selected move. With prior `(0.5, 0.3, 0.2)`, `N = 3`, `x = 0.2`, `c = √2` and visited values `(0, 0.45)`, the first action has posterior mass 0.512571. Retaining only 0.8 total prior mass would reduce the effective penalty and give it 0.484510.

## A Limiting Tie

[tie.py](tie.py) checks a qualification to Lemma D.3 in the
[conference appendix](https://raw.githubusercontent.com/mlresearch/v306/main/assets/howard26a/howard26a.pdf#page=15).
Both root choices have minimax value zero. The first draws immediately. The second lets the opponent draw or lose one. Priors are uniform with value zero and `c = 1`. For `N = 4k + 3` each root action gets `2k + 1` credits and each opponent action gets `k`.

Solving the two binary optimizations directly gives the opponent's loss probability `b`, the root Q gap `Δ` and the second action's probability.

```text
h = 1 / √(2k)                       b = h / (1 + h + √(1 + h²))
Δ = 2k b / (2k + 1)                 r = Δ √(4k + 2)
π₂ = 1 − 1 / (1 + r + √(1 + r²))
```

The gap tends to zero while `r` tends to `1/√2`. Thus `π₂` tends to `(1 − √2 + √3) / 2 ≈ 0.658919`, even though its allocation fraction stays at 1/2. For a proportional split among limiting ties, Lemma D.3 needs an additional rate condition, for example pairwise gaps of order `o(λ)` within the tied set. Both moves in this example remain minimax optimal.
