# Choosing a Policy During Training

**Averaging Q values across nine checkpoints improved mean return on all three tasks.** The best loss depended on the task. The ranking auxiliary beat Huber on every FrozenLake seed when we averaged returns over time. It hurt on CliffWalking. Both results concern Double DQN with a target copy every 28 updates.

## Three Ways to Compare Decisions

The [protocol](protocol.md) followed 3,072 fits through 27,648 checkpoints, including fixed periods 14 and 28. Each fit received 1,536 complete shuffled updates. The 256 paired seeds came from two new panels. Each cell below gives a change in 256-step discounted return from a uniformly chosen live state. Brackets are approximate simultaneous 95% intervals across these nine contrasts. Seven passed both criteria, a positive lower bound and a positive change in both panels.

| Task | Ranking vs. Huber over time | Validation Regret vs. Validation Huber | Average Q vs. Final |
|---|---:|---:|---:|
| CliffWalking | −0.393 [−0.568, −0.217] | +0.127 [−0.003, 0.257] | +0.350 [0.121, 0.579] |
| FrozenLake | +0.02718 [0.02525, 0.02910] | +0.00860 [0.00207, 0.01514] | +0.02351 [0.01797, 0.02906] |
| Inventory | +0.0976 [0.0557, 0.1396] | +0.4499 [0.2739, 0.6258] | +0.7725 [0.6316, 0.9133] |

The first column compares objectives. It averages the return of nine policies over training. The last two columns use the same Huber fit. Validation chooses one checkpoint. Average Q takes the mean prediction for each legal action, then picks its maximizer once per state. This rule needs no validation data. Without caching, a new observation requires nine forward passes. See the [single-network comparison](single/README.md) and the [comparison with a tuned checkpoint](size/README.md).

| Task | Final | Lowest Training Loss | Lowest Validation Huber | Least Validation Regret | Average Q | Wins / Ties / Losses vs. Final |
|---|---:|---:|---:|---:|---:|---:|
| CliffWalking | −6.607 | −6.375 | −6.386 | −6.259 | −6.257 | 37 / 219 / 0 |
| FrozenLake | 0.26052 | 0.22986 | 0.26042 | 0.26903 | 0.28403 | 179 / 31 / 46 |
| Inventory | 10.313 | 10.437 | 10.229 | 10.679 | 11.085 | 211 / 30 / 15 |

The last column compares average Q with the final policy. Return fell in 46 lake pairs and 15 inventory pairs. Choosing the lowest late training Huber cost 0.03066 on the lake and gained 0.23263 on the cliff relative to using the last model. Those comparisons are descriptive.

## What Validation Knows

The [selector](validation.py) samples eight new transitions for every legal state-action pair and computes 256 optimality backups on those empirical frequencies. That costs 1,184 draws on the cliff, 352 on the lake, and 440 in inventory. All candidates share the draws. Regret measures how much estimated value the selected action leaves on the table. A tie selects the latest checkpoint. Action ties follow the shuffled legal order.

All states occur in training. On deterministic CliffWalking the validation samples reveal the entire transition law. This gives the selector unusually strong information. The stochastic tasks test fresh transition draws on known states. None of these tests establishes performance on unseen states or new tasks.

## Reproduce

The [training worker](../../../../../../../burn/bench/q_control/snapshots.rs) emits predictions and late losses. The [first](../../../../../../measurements/index.md#q-selection) and [second](../../../../../../measurements/index.md#q-selection) archives preserve every checkpoint. The [summary](../../../../../../measurements/samples.md) (`summary.tsv`) includes both panels and all fixed-step and selected readouts. Before collection, a previous seed reproduced the [1,024-step archive](../README.md) for the four shared arms on all three tasks. A test also checks that longer training preserves the earlier readout.

The [manifest](protocol.sha256) froze the hypotheses, worker inputs, binary digest, and a local [seed commitment](commitment.sha256). The [source list](training.sha256) covers selected training files. The Python analysis followed the protocol and was completed after the seeds were available. There was no external seed custodian. Run the following from the repository root.

```sh
set -e -o pipefail
d=crates/bench/compare/training/quality/refresh/decisions/selection
sha256sum -c "$d/training.sha256"
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c commitment.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
```

To replay the collection on CPU, use the following commands. They leave the new archives in a separate directory.

```sh
binary=$(cargo test --manifest-path crates/burn/Cargo.toml --locked --release \
  --features cpu-fast,mlp-plan --example q_control --no-run --message-format=json |
  python3 -BS -c 'import json,sys; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="q_control"))')
out=$(mktemp -d)
while read -r panel first initial validation n; do
  python3 -BS "$d/collect.py" "$binary" "$out/$panel.jsonl.xz" "$first" "$initial" "$n" --jobs 4
  cmp <(xz -dc "$out/$panel.jsonl.xz") <(xz -dc "$d/$panel.jsonl.xz")
done < "$d/seeds.tsv"
```
