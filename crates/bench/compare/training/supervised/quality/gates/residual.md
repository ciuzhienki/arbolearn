# The Three Remaining Failures

Three failures remained after [changing one ReLU derivative](backward.md). We supplied the entire Rust sequence of backward masks to JAX and left the forward calculation unchanged. At update 129, two cases came within tolerance under this intervention. The [original plan panel](../plan/README.md) still has all 18 failures.

* **Classification 410.** The original trajectories differed at 135 coordinates. In the new fit the supplied mask differed from the current JAX decision at one coordinate on each of updates 22, 58, and 121. The final maximum parameter gap fell from 0.00241819 with one flip to 1.22190e-6.
* **Regression 401.** The original masks differed at 501 coordinates. The new fit had two edits, at updates 7 and 89. The final maximum parameter gap fell from 0.000701334 to 1.16229e-6.
* **Classification 409.** The original masks already agreed. The complete replay made no edits. Scores still failed at row 360, class 7, with identical predicted classes on all 512 rows. Recomputing that output in f64 still put it outside tolerance.

## Where the Score Gap Came From

The [protocol](residual-protocol.md) splits the first failing score, Rust minus JAX. The entries after Index use units of 10⁻⁶. For the two final f32 models, Hidden multiplies the difference of f64 hidden activations by the mean output weights. Weights multiplies the mean activations by the weight difference. These dot products and the output bias difference sum to the f64 gap. Evaluation adds the difference in rounding from evaluating both models in f32. Each limit uses the corresponding JAX score.

| Case | Seed | Index | Hidden | Weights | Bias | Float64 Gap | Float64 Limit | Evaluation | Float32 Gap | Float32 Limit | Float64 Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ce-wide | 409 | 2887 | 4.7079908 | 2.2256257 | -0.0223517 | 6.9112648 | 6.7014481 | 0.1742374 | 7.0855021 | 6.7014561 | Fail |

The two models already differ by more than the limit before adding the evaluation term. The split describes the final output. It does not locate the first source of parameter drift.

## All 52 Pairs

Original, One Flip, and Full Sequence count failures at update 129. One Flip retains the original result wherever there was no trigger. Original Bits compares masks on the two original trajectories. Edited Bits compares the prescribed Rust mask with the decision from the **current** JAX input after earlier edits. A changed trajectory can avoid later disagreements or create new ones.

| Case | Pairs | Original | One Flip | Full Sequence | Edited Pairs | Original Bits | Edited Bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-wide | 13 | 10 | 2 | 1 | 9 | 649 | 11 |
| ce-wide-powi | 13 | 1 | 0 | 0 | 1 | 47 | 1 |
| mse-wide | 13 | 5 | 1 | 0 | 5 | 545 | 6 |
| mse-wide-powi | 13 | 2 | 0 | 0 | 2 | 199 | 2 |
| Total | 52 | 18 | 3 | 1 | 17 | 1440 | 20 |

All 35 pairs without an edit kept their original JAX state digest and final results. The 15 pairs with one edit matched the earlier single intervention on final gaps, metrics, and label counts. Only classification 410 and regression 401 had multiple edits. All 52 replays met tolerance at 0, 1, and 33 updates. No observer failed.

These paired runs use the Rust masks throughout training on known fixtures. They establish sensitivity within these pairs. They cannot qualify a run for timing or predict how often the effect will occur on new data.

## Verify and Repeat

At runtime, [the replay](residual.py) regenerated both mask sequences and checked their hashes. The control supplied JAX with its own masks. A single digest over all 129 post-update states and losses had to match the original. It covered the parameters, both Adam moments, and the clock. The script checked final predictions separately. With Rust masks, the states before the first edit and the losses through that update had to agree exactly with the control.

The [archive](../../../../../measurements/index.md#supervised-quality) keeps the resulting state digest, edit locations and counts, checkpoint verdicts, final summaries, and the score split. It omits the stepwise states and the separate control trace. The [offline reader](verify_residual.py) checks the available evidence against both earlier archives. It verifies the signed sums and reads the stored f64 limit. Checking the full control trajectory or recomputing that limit and the individual dot products requires a replay.

```sh
dir=crates/bench/compare/training/supervised/quality/gates
python3 -BS "$dir/verify_residual.py" --readme
```

The [earlier run](backward.md#verify-and-repeat) identifies the shared inputs and executable. The additional SHA-256 digests are below.

```text
fdba6347e6e0abd9f5e838b3636679f4fa3ef4a615fd60ed00a0629735681f76  residual-protocol.md
7794e1774e40d9c50deaba7a13a1a909ff59975e271801a883eac095ad677722  residual.py
55fe608b324bdc6e63c694db6660d7eaa9193d29060099c504d152f8c35713ca  residual.jsonl
```

To repeat the measurements, use the [same Bash loop](backward.md#verify-and-repeat) with a fresh output directory. Replace `backward.py` with `residual.py` and `verify_backward.py` with `verify_residual.py`. For the pilot use `taskset -c 4 nice -n 14` and `--case ce-wide --seed 410`. The pilot matched that row of the full replay byte for byte.
