# Sharing the Online Pass in Double DQN

This experiment changes only disposable copies of the historical JAX worker. It leaves the [regular comparison](../../../../training/control_jax.py) and the [solo driver](../../live/runtime.patch) unchanged. Both candidates use a single online pass over current and successor rows. Double DQN still selects the legal action with the online network and evaluates that action with the target network. Only current rows contribute gradients.

- **Control** runs the two original online passes.
- **[VJP](vjp.patch)** is the primary candidate. Each affine layer joins the rows for its forward product. Its custom vector-Jacobian product uses only the saved current rows for differentiation.
- **[Naive](naive.patch)** joins the rows once and stops gradients at the successor scores. Automatic differentiation still processes both sets of rows. The patch zeros closed and invalid successor inputs for the online pass to avoid multiplying a zero cotangent by infinity. It rejects live features containing infinity or NaN even if ReLU could hide them. The historical replay requires finite features.

## Rebuild the Comparison

Run from the repository root with Python 3.11 or later and GNU patch. [Staging](stage.py) calls the [historical installer](../../live/stage.py) and writes three new trees. It verifies the exact driver and worker hashes. Removing the candidate branch from the syntax tree recovers the original update function, including Adam, target synchronization, and the fallback for other methods. All existing functions outside the loss and bootstrap also match the control after this check.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/joint
base=$(mktemp -d)
python3 -BS "$study/stage.py" "$base/workers"
```

Each of `control`, `vjp`, and `naive` contains its own `solo_jax.py`. Run that driver from its own directory. Keep the same inputs, unroll, device, and XLA settings across workers. The driver keeps two groups resident, uploads the global Adam controls for each call, reads the loss vector, and waits for the new state. It retains the previous state during the update.

## Check the Work and Values

The [CPU check](check.py) stages its own copies and verifies that its scan matches the driver's syntax tree. The first command lowers the three methods from their shapes alone. The second also runs a short replay. Set `lake` to the Lake values file from [the published worker](../README.md#run-the-cuda-worker) or the [earlier experiment](../../live/README.md#record-fresh-processes). Use `--lower-only` with `--values` to verify the inputs and schedule without performing updates.

```sh
python3 -B "$study/check.py"
python3 -B "$study/check.py" --values "$lake"
```

For Lake, each update has 17 current and 17 successor rows, 16 inputs, 31 hidden units, and four actions. These counts are per update in StableHLO at unroll one. They include only multiplications inside matrix products.

| Worker | Matrix Products | Backward Rows | Multiplications |
|---|---:|---:|---:|
| Control | 9 | 17 | 44,268 |
| VJP | 7 | 17 | 44,268 |
| Naive | 7 | 34 | 56,916 |

Cliff DQN and the fixed-return shape check each produced identical StableHLO across all three workers. Joining rows adds concatenation and slicing. Compiler optimizations, kernel choices, and rounding can change with matrix shape. These counts alone cannot establish a speedup.

On CPU with JAX 0.12.1 and NumPy 2.5.5, the Lake replay used seed 41, a two-step prefix, and the first group of 35 updates. It compared every loss and both snapshots of the online weights, target weights, two Adam moments, and step count. The input and schedule hashes matched the historical run. VJP had zero maximum absolute difference throughout. Naive differed by up to 3.73 × 10⁻⁹ in loss, 1.50 × 10⁻⁸ in weights, 9.32 × 10⁻¹⁰ in the first moment, and 4.55 × 10⁻¹³ in the second. Both met the driver's absolute and relative tolerances of 5 × 10⁻⁶ and 5 × 10⁻⁵. A near tie can still change the selected action on another backend or over the full trajectory.
