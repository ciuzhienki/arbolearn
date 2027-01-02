# Where One-Step Search Changes the Wrong Action

The [replay checks](../README.md) left a question about each rejected or accepted change. Did the empirical transition model mislead the search at the current state, or did the network misvalue what happens next? Keep the **same two actions** in every comparison. On Cliff, all 295 harmful proposals disappeared when the network leaf was replaced with the true value of following the greedy policy. On Inventory, correcting the root alone fixed 37 harmful rankings, and 26 required both corrections.

This is an exploratory diagnosis of the original 32 replay seeds. Their policy returns were already known. The [separate widening study](../scope/README.md) tests a new hypothesis on new seeds.

## Reading the Four Comparisons

At each state where Search differs from Direct, subtract the Direct action's one-step score from the Search action's score. Use the original legal order and a 256-decision horizon. **F** is the model estimated from training replay and **T** is the exact task model. **Q** gives the maximum trained action score at the successor. A model in the second position means the value of following Direct for 255 remaining decisions in that model.

| Root Model | Network Leaf | Exact Direct Continuation |
|---|---|---|
| Training replay | FQ is the original ranking | FT corrects the leaf |
| Exact dynamics | TQ corrects the root | TT is the reference advantage |

The root includes the immediate reward, successor law, and recorded discount. Empirical observations carry the learner discount in f32. The exact model applies 0.95 in f64. These replacements isolate score inputs. A learned Q leaf can itself reflect sample errors. TT measures a one-decision deviation followed by Direct. Deployment changes future decisions as well.

A harmful proposal has TT below −1e-9. A correction removes a strict preference if the new margin is at most 1e-9. No FQ, FT or TQ in this harmful subset fell within the tie tolerance. The four correction columns below are mutually exclusive. **Either** means each correction works by itself. **Both** means neither works alone.

| Task | Proposals | Harmful | Root Only | Leaf Only | Either | Both |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 695 | 158 | 17 | 121 | 15 | 5 |
| Inventory | 523 | 131 | 37 | 58 | 10 | 26 |
| Cliff | 3,657 | 295 | 0 | 295 | 0 | 0 |

The [aggregate table](../../../../../../../../crates/bench/measurements/samples.md) (`attribution.csv`) also splits counts by update. Each proposal is one state in a fitted policy at a checkpoint. Repeated fits and checkpoints share data. These counts describe mechanisms and carry no independent-sample significance claim. State occupancy matters. Of Cliff's 295 harmful proposals, 28 made a negative contribution from reset under Search. The [performance-difference calculation](../../../../../../../../src/rl/mdp/_policy/_comparison.rs) follows the candidate's discounted state distribution with the actual time remaining.

## What a Second Estimate Can Miss

**Single** evaluates both the root and Direct continuation on F, giving FF. **Held** also requires a nonnegative estimate BB on a separate stream of the same length. **Split** uses the two alternating partitions from the original study. The following counts give **harmful changes accepted / helpful changes rejected**, excluding TT ties.

| Task | Single | Split | Held |
|---|---:|---:|---:|
| Lake | 29 / 34 | 13 / 98 | 8 / 62 |
| Inventory | 67 / 19 | 36 / 60 | 23 / 34 |
| Cliff | 0 / 0 | 0 / 0 | 0 / 0 |

Among Single's 67 harmful Inventory decisions, replacing the root with T while retaining F's Direct continuation removed 53 wrong rankings. Replacing only the continuation removed nine. These counts overlap in eight cases. The `single_*` correction columns partition these failures using TF and FT.

At Inventory update 128 with replay 4502100, model seed 5502100 and second stream 6502100, each action below has 39 or 40 observations per stream. Agreement still failed in both directions.

| Stock | Change in Order | FF | BB | TT | Held |
|---|---:|---:|---:|---:|---|
| 1 | 1 → 2 | +0.15245 | −0.05094 | +0.11980 | Reject |
| 2 | 0 → 1 | +0.04332 | +0.04549 | −0.08020 | Accept |

The additional controls keep the same proposal and compare the mean of FF and BB with the mean of FB and BF. The latter swaps continuation estimates between streams. Inventory accepted 46 harmful changes with the first method and 43 with the second. Both rejected 11 helpful changes. The network and proposal still depend on F, so this swap cannot remove all dependence on the training sample. PP uses both streams in one model. The `all_*` controls expand the comparison to every legal action, exposing the [continuation issue](../scope/README.md).

## Reproduce

Apply the [base patch](../../../../../../../../crates/bench/compare/training/q_guard/replay_guard.patch) and [diagnostic patch](../../../../../../../../crates/bench/compare/training/q_guard/attribution.patch) in a disposable source copy with its own Cargo target. Run from the repository root. The CPU setup and seed schedule match the [original study](../README.md). The empirical decisions are sealed before the exact model supplies diagnostic scores. The previous seed-41 pilot and all 192 training trajectories matched the original records after removing the diagnostic field.

```bash
set -euo pipefail
study=docs/performance/burn/cpu/stability/replay/guard/attribution
patches=crates/bench/compare/training/q_guard
out=$(mktemp -d)
git apply "$patches/replay_guard.patch"
git apply "$patches/attribution.patch"
export CARGO_TARGET_DIR="$out/build" RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example q_control
bin="$CARGO_TARGET_DIR/release/examples/q_control"
unset MCTS_GUARD_SCOPE
export MCTS_GUARD_AUDIT=1
for i in {0..31}; do
  for m in $((4502100+i)) $((5502100+i)); do
    "$bin" --study $((4502100+i)) "$m" --holdout $((6502100+i))
  done
done > "$out/audit.jsonl"
python3 -BS "$study/attribute.py" "$out/audit.jsonl" --out "$out"
cmp "$study/attribution.csv" "$out/attribution.csv"
```

The [exporter](attribute.py) first checks the original frozen policies and returns against the archive. A changed CPU reduction can change a near tie. Keep such a run separate. The local `pairs.csv` contains all 4,875 comparisons, empirical support, and state losses. Root error is FT − TT, leaf error is TQ − TT, and the interaction is FQ − FT − TQ + TT. Their sum recovers FQ − TT. The local `contrasts.csv` reports policy return changes per task and checkpoint, with standard errors over 32 replay seeds after averaging the two initializations. Only the aggregate attribution table is stored here.
