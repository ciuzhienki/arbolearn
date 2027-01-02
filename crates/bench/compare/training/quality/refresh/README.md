# What One Target Copy Changes

On deterministic CliffWalking, keeping a scheduled copy improved Double DQN success from reset by **3.44 percentage points** on 48 new seed pairs. The estimated change over the other 36 starts was **−0.19 points**. An apparent loss away from reset in the first panel failed the [confirmation criterion](confirm/protocol.md). The reset is an unusually favorable place to measure this intervention.

## How the Comparison Works

The [CPU worker](../../../../../burn/bench/q_control/refresh.rs) holds the replay, initialization and optimizer state fixed at each intervention. The target supplies a label before the online update. Copying the updated online weights into the target can only affect later updates. At step 7, for example, both learners see the same old target. Only one copies the weights. We compare them after step 14, then discard the branch that skipped the copy. The final comparison runs from step 1,022 to 1,024. Each fork skips exactly one copy.

The worker checks the loss bits and online weights on the forked step, the retained target on the skipped branch, the copied weights on the ordinary branch and the subsequent update clock. It checks all 1,024 loss values and both final parameter vectors against a separate uninterrupted fit. Every fitted policy uses first-maximum tie breaking in the recorded legal order. Scoring never feeds back into training.

The [initial protocol](protocol.md) uses 6 historical and 12 new pairs of data and initialization seeds. DQN and Double DQN share each pair. The [reviewer](review.py) derives optimal Q from safe path lengths. It composes the deterministic transition map eight times to evaluate all 37 starts for 256 decisions at discount 0.95. A second implementation follows paths until a goal or repeated state. They agreed on all 10,584 policies. The [held-out comparison](confirm/review.py) retains every greedy decision and the digest of each full trace after verifying the values and returns.

## Action Gaps along Training

This table uses the 12 new seeds per estimator in the [initial results](../../../../measurements/samples.md) (`summary.tsv`). Endpoint counts refer to the final update. Changes compare consecutive observations, starting at step zero. For each change in reset success, follow the shared path to the first different command. The gap is the top Q value minus the runner-up there. Medians pool changes within an estimator. None of the 539 flips had a tied maximum at that state on either side.

| Estimator | Reset Goals | Other Goals | Goal Gains | Goal Losses | Losses with Lower Q RMSE | Median Gap Before | Median Gap After |
|---|---:|---:|---:|---:|---:|---:|---:|
| DQN | 3/12 | 279/432 | 132 | 129 | 65 | 0.2456 | 0.2042 |
| Double DQN | 8/12 | 361/432 | 143 | 135 | 60 | 0.2417 | 0.1799 |

For Double DQN data seed 1877008, training from update 959 to 966 reduced Q RMSE from 0.52536 to 0.41476. State 24 switched from right to up. The top-two gap narrowed from 0.43131 to 0.00596. The new policy goes 36 → 24 → 12 → 12 and stays there. A [regression test](test_review.py) checks the path and the strictly positive gap. This is an observation along training. The paired forks below isolate the effect of the copy itself.

## Same Update, Different Target History

Changes are regular minus skipped success in percentage points. Each seed contributes the average of 146 interventions. Standard errors use the variation across seeds, with the other 36 starts averaged within each intervention. Starts and checkpoints from one fit are dependent.

| Panel | Estimator | Seed Pairs | Reset Change ± SE | Other Starts Change ± SE |
|---|---|---:|---:|---:|
| Fresh | DQN | 12 | +4.74 ± 1.42 | +3.04 ± 0.61 |
| Fresh | Double DQN | 12 | +3.65 ± 1.18 | −1.47 ± 0.47 |
| Confirmation | DQN | 48 | +4.74 ± 0.34 | +2.94 ± 0.28 |
| Confirmation | Double DQN | 48 | +3.44 ± 0.46 | −0.19 ± 0.28 |

In the [confirmation results](../../../../measurements/samples.md) (`confirm/summary.tsv`), the Double DQN change from reset was positive on 40 seeds, zero on one, and negative on seven. The one-sided sign test gives p = 5.35 × 10⁻⁷. Away from reset, 28 seeds fell and 20 improved, p = 0.156. Both tests had to pass 0.025 to claim a reversal. The mean reset change was +2.63 points in the first half and +4.25 in the second. The three other rows went from −1.15 points at the top of the grid to +0.60 immediately above the cliff. The row and time splits are descriptive. The [sustained comparison](periods/README.md) trains from scratch with a copy every seven or fourteen updates. The longer period improved Double DQN return on the cliff in 40 of 48 pairs. The difference varied across tasks.

## Which Decisions Improve?

The [decision study](decisions/README.md) compares Huber, centered residuals, pair differences, and a ranking penalty. It measures optimal-action regret and tests a target clock that responds to action changes. The [checkpoint study](decisions/selection/README.md) tests how those effects evolve over training. A [single-network comparison](decisions/selection/single/README.md) measures what survives when nine predictions become one forward pass.

## Historical CUDA Comparison

The same six seeds per estimator gave three reset successes in both CPU Burn and the [archived A16 rolling fits](../README.md). Double DQN gained seed 8501 and lost seed 8505 on CPU. Eleven of the 12 final policies differed somewhere. The first differing f32 loss appeared between steps 8 and 28. The [last table](../../../../measurements/samples.md) (`summary.tsv`) compares the stored GPU outputs with the new CPU runs. Backend, execution plan, and build conditions differ. This study cannot attribute the changes to one operator.

## Reproduce

Run from the repository root. The original collection used the default CPU backend on x86-64 with Rust 1.101.0. The worker emits JSON. The collector stores each 37 × 4 action array as little-endian f32 bytes in hexadecimal. Losses and Rust quality measurements remain numeric. In the confirmation archive each string has one physical action digit per live state in order. The observation steps are zero, positive multiples of seven through 1,022 and 1,024. The omitted branch starts at the third observation.

```sh
d=crates/bench/compare/training/quality/refresh
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/confirm/review.py" | diff -u "$d/confirm/summary.tsv" -
python3 -BS "$d/test_review.py"
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --example q_control
bin=crates/burn/target/release/examples/q_control
out=$(mktemp -d)
python3 -BS "$d/collect.py" "$bin" "$out/runs.xz" --jobs 4
python3 -BS "$d/collect.py" "$bin" "$out/policies.xz" --jobs 4 --confirm
cmp <(xz -dc "$d/runs.jsonl.xz") <(xz -dc "$out/runs.xz")
cmp <(xz -dc "$d/confirm/policies.jsonl.xz") <(xz -dc "$out/policies.xz")
```

The last two Bash commands compare uncompressed records. Recollection on the same CPU matched all 36 full traces and 96 policy records, including their trace digests. Keep results from different backends separate.
