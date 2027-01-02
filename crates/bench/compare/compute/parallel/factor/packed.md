# Packed CPU Evaluation

[The Rust worker](packed.rs) evaluates a supplied finite graph. The model, outcome weights, support, and leaf values are inputs. The worker does no sampling, prediction, graph construction from an environment, or search for new actions. It evaluates every state, including disconnected components, once per rule.

## Interface

Use `mod packed;` from a sibling driver or specify the file with Rust's `path` attribute. Both constructors validate the full input and return `Result<Graph, String>`. `Graph::parse(text)` accepts a single graph. `Graph::new(levels, states, actions, outcomes)` accepts slices in the same order. Use `usize` for indices and `f64` for real numbers.

| Input | Fields | Meaning |
| --- | --- | --- |
| First line | `L S A E` | Counts of levels, states, actions, and outcomes |
| Second line | `0 ... S` | Strictly increasing level boundaries, including both ends |
| Each of S states | `v m t a` | Prediction, prediction fraction, penalty, and cumulative action end |
| Each of A actions | `p e` | Positive prior weight and cumulative outcome end |
| Each of E outcomes | `w r d j` | Positive external weight, reward, signed discount, and child state |

Indices start at zero. Ends are exclusive. Each state takes the actions from the previous end to its own. The first range starts at zero. Each action uses the same convention for its outcomes and must have at least one. A state with no actions is a leaf and requires `m = 1`. Every child must be in a later level. A zero discount requires a leaf. Graphs must have at least one state. All real inputs must be finite, with `0 <= m <= 1`, `t > 0`, and `-1 <= d <= 1`.

```rust
use packed::{Graph, Rule};

fn evaluate(graph: &Graph) -> Result<(), String> {
    let mut out = graph.output();
    for rule in Rule::ALL {
        graph.solve_into(rule, &mut out)?;
        std::hint::black_box(&out);
    }
    Ok(())
}
```

`graph.solve(rule)` allocates a fresh `Output`. A successful `solve_into` overwrites all five vectors without a heap allocation. Discard partial results after an error. Charge validation, packing, prior logarithms, and output allocation separately when measuring repeated evaluation. Include them in a one-use comparison. Updating the rule can change child values and therefore parent action values. Only the input representation is shared.

The executable reads standard input. With no arguments it writes six lines for each rule, in order `prior`, `max`, `forward`, and `reverse`. Supply one of these names to evaluate a single rule. The rule name precedes five space-separated numeric rows in field order `values`, `q`, `policy`, `best`, and `mode`. Empty arrays use empty lines. The action arrays follow global action order. The state arrays `best` and `mode` report the first local maxima of Q and probability in binary64, with −1 on leaves. Near ties can change these indices even when value errors are tiny. Invalid input or failed arithmetic returns a nonzero status before printing results.

## One Pass per Rule

The three offset arrays identify consecutive states per level, actions per state, and outcomes per action. The current loop is serial. It finishes later levels first. Within a level each state reads only immutable arrays and values from finished levels. Its writes occupy one state slot in each state array and a disjoint contiguous range in each action array. A parallel implementation could split only at state boundaries and wait for the entire level before processing its predecessor. This gives no speedup within a single wide state.

On a 64-bit target the graph's vector elements occupy `8(L + 3) + 32S + 24A + 32E` bytes, including the stored log priors. One output adds `24S + 16A` bytes. The kernel uses constant stack space and borrows the current policy slice for temporary action scores. These counts exclude vector headers, allocator overhead, and spare capacity. The text parser temporarily also holds the input and tuple rows. The executable holds all requested outputs before writing any. A benchmark using the module can reuse just one.

## Numerical Rules

Each row of positive weights is divided by its largest weight, then by its compensated sum. For subnormal probabilities the worker rescales before the final division. It keeps a logarithm of the scaled prior before rounding the probability back to binary64. A positive weight that becomes zero is rejected. Rounding close to the smallest positive number can still change that last bit. The solver computes `Q = sum w (r + d V_child)` with normalized outcome probabilities. When there are several outcomes the compensated sum takes reward and continuation as separate terms. When all normalized weights agree, it divides once at the end. If the sum overflows, it retries with normalized weights on the combined terms. Prior uses the normalized prior. Max puts all mass on the first best action. For both KL rules define `g = (max Q − Q) / t`. Forward maximizes return less `t KL(policy || prior)`. It applies the exponential function to `log p − g` after subtracting the largest score. Underflow to zero is allowed in this final distribution. Reverse maximizes return less `t KL(prior || policy)`. It requires every resulting probability to remain positive. When subtracting opposite signs overflows, the worker halves both scores and the penalty before computing the gap. An infinite scaled gap contributes zero to the forward update. Reverse uses a vanishing term in the normalizer and computes the final tail from the inverse gap. It rejects a probability erased by underflow.

The reverse first-order conditions give `policy_i = p_i / (z + g_i)`. The normalizer decreases strictly with positive `z`. At `z = 1` the total is at most one. Each probability is at most one, so the root is at least `max(p_i − g_i)`, strictly positive because one gap vanishes. Start at half that lower bound to allow for rounding of the prior. The equivalent residual `sum p_i (1 − z − g_i) / (z + g_i)` avoids subtracting two rounded totals near one. The solver uses at most eight guarded Newton steps and falls back to bisecting the ordered positive floating-point encodings. The bracket then needs at most 63 splits. The output is normalized again.

Even a macroscopic probability can depend on a shift smaller than the smallest normal number. If any prior is subnormal or the prior of the first best action is below twice that threshold, small denominators use units of `2^-1022`. The solver scales very small action differences before division. For example, with prior weights `[2^-1074, 1]`, values `[1.6, 0]`, and unit penalty, the first probability is approximately 0.375. Rounding the shift to an adjacent binary64 number in the original units can materially distort it.

Each internal state propagates `m v + (1 − m) sum policy_i Q_i`. No KL penalty enters that return. Leaves propagate their prediction. The rules do not guarantee exact arithmetic under severe cancellation or preservation of exact mathematical ties.

## Standalone Checks

From the source root, run the [synthetic tests](test_packed.rs) and the two-action example. The first action has probability one half under the prior, one under max, `1 / (1 + exp(−1))` under forward, and `1 / sqrt(2)` under reverse.

```sh
d=crates/bench/compare/compute/parallel/factor
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/packed.XXXXXXXX")
rustc --edition=2024 -O --test "$d/test_packed.rs" -o "$w/tests"
"$w/tests" --test-threads=1
rustc --edition=2024 -O "$d/packed.rs" -o "$w/packed"
"$w/packed" <<'GRAPH'
2 2 2 2
0 1 2
0 0 1 2
0 1 1 2
1 1
1 2
1 1 0 1
1 0 0 1
GRAPH
```
