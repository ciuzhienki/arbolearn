# Averaging against a Tuned Checkpoint

**A single model with averaged weights improved mean return on all three tasks** relative to a fixed checkpoint selected on [earlier data](../README.md). So did averaging nine Q predictions. The weight average needs one forward pass on an uncached state. The nine predictions need nine. The two policies differed on 466 of 15,616 Huber decisions.

## What the Reference Knows

On the previous 256 seeds, we selected the best of nine training steps separately for each task and loss by exact mean return. We kept that step for every new seed. With Huber, the fixed step was 1,152 on CliffWalking, 1,408 on FrozenLake, and 512 in inventory. This is a reference an experimenter could choose after a development study. It can lose to the final model on new data.

The [new comparison](protocol.md) uses two panels of 128 seed pairs. Each fit received 1,536 Double DQN updates, a target copy every 28 updates, and no new validation draws. The Huber and ranking trajectories shared replay and starting weights. Each readout uses a single trajectory. A deployment that stops at the fixed checkpoint could save training work, especially in inventory.

## Paired Return Differences

The table uses Huber and the average 256-step return over live starts. Brackets give approximate simultaneous 95% intervals across nine comparisons. Eight lower bounds were positive with positive means in both panels.

| Task | Averaged Weights vs. Fixed | Nine Predictions vs. Fixed | Nine Predictions vs. Three |
|---|---:|---:|---:|
| CliffWalking | +0.322 [0.103, 0.541] | +0.323 [0.104, 0.543] | +0.070 [−0.008, 0.147] |
| FrozenLake | +0.02842 [0.02284, 0.03399] | +0.02542 [0.01970, 0.03115] | +0.01730 [0.01312, 0.02148] |
| Inventory | +0.530 [0.412, 0.648] | +0.519 [0.398, 0.639] | +0.236 [0.163, 0.308] |

The three predictions come from steps 512, 1,024, and 1,536. The nine start and end at the same steps. The intermediate points reduce the weight on the early model. On FrozenLake the last three snapshots alone gained 0.01388 over the three equally spaced ones. The number of passes alone cannot explain the difference. On the cliff nine beat three in 19 pairs, tied in 236, and lost in one. The interval includes zero. It gives little evidence about equivalence.

| Task | Fixed | Final | Averaged Weights | Three Predictions | Nine Predictions | Weight Wins / Ties / Losses vs. Fixed |
|---|---:|---:|---:|---:|---:|---:|
| CliffWalking | −6.581 | −6.521 | −6.259 | −6.328 | −6.258 | 39 / 217 / 0 |
| FrozenLake | 0.25998 | 0.26103 | 0.28839 | 0.26810 | 0.28540 | 190 / 28 / 38 |
| Inventory | 10.533 | 10.279 | 11.063 | 10.816 | 11.051 | 174 / 46 / 36 |

The [full table](../../../../../../../measurements/samples.md) (`summary.tsv`) covers both objectives, every panel, and all eight readouts. The `changes` column counts different greedy actions relative to the nine predictions. The weight comparison with those predictions is descriptive. With a fixed architecture and one training trajectory, the [worker](../../../../../../../../burn/bench/q_control/average.rs) sums the parameters in double precision and rounds their mean once. The experiment gives no evidence about averaging independently trained networks or behavior on unseen states.

## Reproduce

The local [manifest](protocol.sha256) covers the plan, reference table, [reviewer](review.py), selected dependencies, worker digest, and [seed commitment](commitment.sha256). The seeds were kept separate until both panels finished. The [first](../../../../../../../measurements/index.md#q-size) and [second](../../../../../../../measurements/index.md#q-size) archives use the [previous format](../single/README.md). They retain the additional spacing and output layers from that worker. Only the readouts specified in this protocol enter the analysis. No external custodian took part. A separate run on AArch64 reproduced both x86-64 archives byte for byte.

From the repository root, check the existing archives first. For an independent check run `scripts/test/values`. It uses the public Rust models to evaluate all 12,288 policies from these panels and 15,360 from the earlier compression study. To repeat training with Bash, set `binary` as in the [checkpoint experiment](../README.md) and run the second block.

```sh
set -e -o pipefail
d=crates/bench/compare/training/quality/refresh/decisions/selection/size
sha256sum -c "$d/../single/sources.sha256"
(cd "$d" && sha256sum -c protocol.sha256 commitment.sha256 records.sha256)
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
```

```sh
python3 -BS "$d/../single/verify.py" "$binary"
out=$(mktemp -d)
while read -r panel replay initial n; do
  python3 -BS "$d/../single/gather.py" "$binary" "$out/$panel.jsonl.xz" "$replay" "$initial" "$n" --jobs 3
  cmp <(xz -dc "$out/$panel.jsonl.xz") <(xz -dc "$d/$panel.jsonl.xz")
done < "$d/seeds.tsv"
```
