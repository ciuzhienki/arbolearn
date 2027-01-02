# Exchange the Copy Times

**Responding to a learner's own decisions gave no confirmed gain over replaying an independent learner's copy times.** FrozenLake did worse with its own clock. Both clocks beat period 28 and trailed period 14 on the lake. The choice of fixed baseline changed the conclusion.

## An Independent Control

Each of 128 blocks has two independent learners. First run each with the [stability rule](../protocol.md), which uses changes in greedy actions and shrinking action gaps. Then rerun each learner from its original weights on the same replay with the partner's copy times. The two conditions share exactly the same pair of schedules, including the number of copies and the distribution of target ages at **every** step. The assignment of schedules to learners changes.

We also ran fixed periods 14 and 28. All 3,072 fits received 1,344 Double DQN updates, Huber loss, and 193 reads of the online network. The [protocol](protocol.md) averages the return of nine policies sampled 112 updates apart from step 448. This spacing places both fixed schedules on copy boundaries. The copying step uses the preceding target. Exchanging times is an offline control requiring a partner's trajectory.

| Task | Own vs. Partner | Own vs. 14 | Own vs. 28 |
|---|---:|---:|---:|
| CliffWalking | −0.190 [−0.437, 0.056] | +0.278 [−0.002, 0.558] | −1.730 [−1.973, −1.487] |
| FrozenLake | −0.00208 [−0.00352, −0.00065] | −0.01782 [−0.01961, −0.01602] | +0.01259 [0.01082, 0.01436] |
| Inventory | +0.0020 [−0.0345, 0.0386] | +0.0489 [0.0068, 0.0909] | −0.04581 [−0.09172, 0.00009] |

Brackets give approximate simultaneous 95% intervals for these nine contrasts. Each block contributes the average of two paired changes. The lake comparison against a partner was −0.00211 and −0.00206 on the two panels. Own clocks won 49 blocks and lost 79. The lake gain over 28 and the inventory gain over 14 met both primary criteria. No adaptive clock beat both fixed clocks within one task.

## What Changes with the Readout?

On FrozenLake, the time-averaged Huber residual was 0.01057 with the learner's own clock and 0.01069 with a partner clock. Yet the own clock increased mean optimal-action regret from 0.00952 to 0.01014. At the final step the return difference was only −0.00014 ± 0.00092. Acting on the mean Q of the nine snapshots gave −0.00156 ± 0.00050. These are secondary estimates with one paired standard error.

The [table](../../../../../../measurements/samples.md) (`summary.tsv`) separates `time` (mean of policy returns), `final`, and `average` (the policy from averaged predictions). Copies and end age always describe the full fit. The late loss is the mean of the nine 112-step losses except for `final`, which uses only the last window. The two fixed schedules have 96 and 48 copies. The stability rule averaged 59.95 on the cliff, 62.84 on the lake, and 85.88 in inventory. An identical copy count alone leaves the timing free to vary.

## Reproduce

The [worker](../../../../../../../burn/bench/q_control/exchange.rs) records both directions of each exchange in one row. The [first](../../../../../../measurements/index.md#q-exchange) and [second](../../../../../../measurements/index.md#q-exchange) archives store every clock, instability count, checkpoint prediction, and late loss. The [manifest](protocol.sha256) covers the [local seed commitment](commitment.sha256), collection, analysis, and a [selected source list](sources.sha256). The [reviewer](review.py) checks clock decisions, equal prefixes, partner assignments, legal masks, and all scores. On x86-64 all 3,072 fits reproduced the compressed AArch64 archives byte for byte. The [development comparison](verify.py) matched the original worker on all 18 shared trajectories, including all probe counts, copy steps, and final predictions.

From the repository root, run the first block for offline checks. For collection, set `binary` to the test executable from the [checkpoint instructions](../selection/README.md). The last check also uses a regular release executable.

```sh
set -e -o pipefail
d=crates/bench/compare/training/quality/refresh/decisions/exchange
sha256sum -c "$d/sources.sha256"
(cd "$d" && sha256sum -c protocol.sha256 commitment.sha256 records.sha256)
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
```

```sh
out=$(mktemp -d)
while read -r panel replay initial peer model n; do
  python3 -BS "$d/gather.py" "$binary" "$out/$panel.jsonl.xz" \
    "$replay" "$initial" "$peer" "$model" "$n" --jobs 4
  cmp <(xz -dc "$out/$panel.jsonl.xz") <(xz -dc "$d/$panel.jsonl.xz")
done < "$d/seeds.tsv"
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --example q_control
python3 -BS "$d/gather.py" "$binary" "$out/dev.xz" 3577000 3687000 3577001 3687001 1
python3 -BS "$d/verify.py" crates/burn/target/release/examples/q_control "$out/dev.xz"
```
