# Action Ties in Shared Projections

On [HW5](../../../../crates/bench/measurements/hardware.md), joining training and successor rows changed **160 of 20,360 successor choices**. All flips came from deliberately perturbed output weights. In Double DQN, even a tiny change in online scores can select a different target value.

The [probe](../../../../crates/burn/bench/q_control/projection_probe.rs) compared one shared forward pass with two separate passes. All columns were legal. The first maximum won ties. Training choices are diagnostic only. Replay supplies the actual training actions.

| Separate Score Gap | Training Flips / Rows | Successor Flips / Rows |
| --- | ---: | ---: |
| Exact tie | 33 / 9,398 | 64 / 7,801 |
| 1 to 4 representable float32 steps | 88 / 5,931 | 92 / 5,030 |
| Other near ties | 5 / 3,373 | 4 / 2,451 |
| Separated | 0 / 6,218 | 0 / 5,078 |

For the top two separate scores `a ≥ b`, the remaining near ties satisfy `a − b ≤ 32 × 2⁻²³ × max(1, |a|, |b|)`. This threshold only groups observations.

Neither `random` nor `same` (identical output columns) had flips. Moving each copied coefficient up or down by one representable step (`ulp1`) gave 85 training and 125 successor flips. Four steps (`ulp4`) gave 41 and 35. Both perturbed heads had the same maximum gap on a flip, 1.192e-7 for training and 2.384e-7 for successors.

## Read the Measurements

The [400 records](../../../../crates/bench/measurements/index.md#burn-precision) cover two seeds, five model shapes, four heads, and ten batch pairs. For each seed and input width the probe reused prefixes of 255 training and 253 successor rows. Across four widths, 2,040 training and 2,024 successor input positions produced 24,920 and 20,360 correlated comparisons.

Each bin records `rows`, `flips`, `max_abs`, and `max_flipped_gap`. Check counts before interpreting zero maxima. Absolute score differences peaked at 2.384e-7 for training and 3.576e-7 for successors. With identical upstream derivatives, only output weight gradients differed, in 40 cases by at most 1.192e-7. The probe excludes target construction and optimizer steps.

## Reproduce

HW5 ran Burn 0.22.1 and CubeCL 0.11.4 with `cuBLAS` and `cuBLASLt` 13.1.1.3. The minimal features below passed `cargo clippy` only. The HW5 run also enabled `mlp-plan,resident,search,cube-root,cube-adam,cube-loss,cube-blas`.

```sh
ARBOLEARN_TEST_CUDA=1 cargo test --manifest-path crates/burn/Cargo.toml --release --locked --lib \
  --no-default-features --features profile-graph,cube-lt \
  -- joint_rows_tie_probe --ignored --nocapture --test-threads=1
```
