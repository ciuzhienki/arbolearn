# A Batch Can Change a Double DQN Target

**On Arm the same successor selected different actions alone and in a pair.** In this constructed [near tie](protocol.md), the difference in the online score was only `2^-50`. Because the frozen model valued the actions differently, the target moved by about 0.125. The same public CPU calls on x86-64 produced the same target for both groups. This example establishes a possibility. It cannot tell us how often it occurs in training.

## One Live Successor

The public [replay reader](../../../../../burn/src/dqn/_batch.rs) retains all current rows. It evaluates successors only for nonzero continuations. A batch of three transitions with two terminal outcomes leaves one successor. Repeated live observations remain separate. The [optional plan](../../../../../burn/bench/q_control/plan/cpu/decision.rs) groups features for loss calculations and rejects duplicate state and action slots. Neither path uses the experimental projection table from the [earlier failure](../window/README.md).

Each layout grouped the same six transitions into two calls, with four live successors in total. The first layout split the live rows one and three. The second split them two and two. No model changed between reads. Both builds agreed within each processor. The following numbers refer to ordinary CPU reductions.

| CPU | First Choice Alone | First Choice in Pair | Double DQN Target Alone | Double DQN Target in Pair |
|---|---|---|---|---|
| Arm | 0 | 1 | 2 raised to minus 51 | −0.1249987483 |
| x86-64 | 1 | 1 | −0.1249987483 | −0.1249987483 |

These are strict preferences. The first action scores `2^-51`. The second scores either zero or `2^-50`. With ordinary DQN, the target model selected slot 0 in both layouts. The other five labels agreed under every rule.

For the training comparison, two learners resumed the same serialized checkpoint. They processed identical current features and actions. The second layout required one more successor evaluation per network in that step. The Arm Double DQN losses were zero and 0.00260411459. One online parameter differed. The optional CPU plan reproduced the loss difference. Reusing **the same batches** preserved all five updates across pauses and two target copies. At each separate or resumed step the reports compare by value and the exported online and target parameters by bit pattern. Grouped fits compare every report and only the final networks. These checks do not inspect private Adam buffers or intermediate grouped weights.

## Practical Choices

For repeatable recovery on the same runtime, preserve batch membership, live successor counts, and the reduction setting. In this example `Mlp::from_weights(&weights, &device)?.with_reductions()` chose slot 0 on both CPUs in both layouts. **The exact online scores favor slot 1.** For `u = 2^-23`, the second score is `1/16 + (u - 1)(1 + u)/16 = u²/16 = 2^-50`, twice the first. Rounding the product before adding cancels that score to zero. The explicit path repeated the same numerical error and changed the ordinary x86-64 choice. This comparison concerns the online model's ranking. It says nothing about which action maximizes environment return.

The [example](probe.rs) also duplicates a live input only when reading detached labels. It discards the extra label before training on the original three rows. This matched the two-live-row result and added one model row per network and a host read. This control assumes independent rows. It does not justify changing every model or padding optimizer samples.

In a separate [Arm inference study](../margins/README.md), warm calls with explicit reductions took 2.21 to 2.30 times the ordinary time per requested state. Duplicating the input added 15% to 27%. These are [median ratios](../../../../measurements/samples.md) (`../margins/timing.tsv`) for four other workloads with models already constructed. They do not estimate this example's training cost.

## Verification

The [summary](../../../../measurements/samples.md) (`summary.tsv`) counts four settings per processor once after matching the two builds. The policy column counts changes in the online choice, even when ordinary DQN ignores that choice. The plan column checks one additional loss contrast. Each CPU executed 92 restored steps, including 12 for the plan. The four public settings used 35 optimizer updates each per build, including calibration. The plan used another 38 per processor. Only ordinary Double DQN changed the labels, loss, and weights. The restored count pools both builds. These are deterministic checks after diagnosis, with no sampled seeds or statistical inference.

Both hosts used one training thread. The CPUs were [HW4](../../../../measurements/hardware.md) and [HW1](../../../../measurements/hardware.md). Tool versions were Rust and Cargo 1.101.0, cargo-zigbuild 0.24.0, and Zig 0.17.1. We linked the optimized program to release libraries with default CPU features and with `cpu-fast,mlp-plan`. Other jobs shared the build host. We make no timing claim. The Arm builds used compiler path remapping. Reused dependencies in the fast build also needed equal-length substitutions for build directories in read-only string data. No executable instructions were edited. Recompiling after joining a source comment produced identical executable bytes in all four builds. The Arm fast executable had SHA-256 `246cd44f8f061a4939d018b78508734b4737f653a1aee8e0019d0bbcb6807ca3` before replacement and `74d91d8f326515b80abb45a1e359b2b3415121a0cb725e1e4d01fd0468a55633` after it. A secondary replay of both x86-64 programs on [HW11](../../../../measurements/hardware.md) with FMA matched all 826 output bytes after equivalent path replacements. This check contributes no new sample to the table.

Run these commands from the repository root. The ordinary checks need only Python. The full review needs the four restored records. A fresh CPU run needs the locked Cargo dependencies available offline. Use a new directory per run on each processor.

```sh
study=crates/bench/compare/compute/system/public
python3 -BS "$study/test_review.py"
scripts/test/compute public
python3 -BS "$study/run.py" archives/lab/public-local
```

The [independent checker](review.py) uses exact rational intermediate values to reconstruct the two possible projections, the selected frozen payoff, and the Huber loss. Fresh runs accept either effective rounding and check the consequences. For an exact archive review, use `python3 -BS "$study/review.py" --records DIR --sources` on the measured sources. The checker requires all four record digests and the recorded summary.
