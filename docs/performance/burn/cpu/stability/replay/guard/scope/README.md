# Re-evaluate the Policy Already Selected before Widening Search

Expanding the action set can lower return even with **exact transitions and values**. The next search may still assume that later decisions will follow an older policy. On 32 new replay seeds, using the current policy for those later decisions reduced reset losses from **200 to 78** with the original replay and from **172 to 52** with twice the observations. Each count is out of 576 matched cases. With the exact task model the count fell from **125 to zero**. Empirical models missed every remaining loss.

## A Two-Decision Counterexample

Start with a policy D that earns zero in either state. The first search accepts a policy C that earns 1 now, moves to a second state, then earns 10. Its return at discount 0.95 is 10.5. Now offer an additional action that ends the episode for 2. A search that still uses D as its continuation values the path at 1 and takes the 2. A search that follows C values the path at 10.5 and keeps it.

The same comparison occurs on Inventory after 35 updates with replay 4502123 and model seed 5502123. Under exact dynamics, C scores 11.48215 from reset. Widening with D gives −2.70800. Re-evaluating C first gives 11.79341. Both expanded policies beat D's −5.42011. Comparing each policy only with D would miss this regression.

## What Changed in the Search

The [previous experiment](../README.md) supplies D from a greedy Double DQN and a proposal S from a one-step empirical backup of the trained network. At each state, choose between D and S by estimating both actions followed by D for 255 more decisions. The [root guard](../../../../../../../../src/root/_guard.rs) accepts S if its estimated advantage is nonnegative. This fixes C before widening.

* **Frozen** compares all legal actions followed by D. **Refreshed** compares the same actions followed by C. Both keep C's action on an exact tie for first. Separate variants use the first maximum in the original legal order.
* **Veto** checks only the proposal from Frozen against C using C's continuation. **Checked** evaluates the complete Refreshed policy and C over 256 decisions and falls back to C everywhere if any state would lose in the decision model.

The original empirical model uses N observations. The pooled model uses the same N plus a separate stream of N. Only the first stream trains the network and proposes S. Each decision model has its own C. Both empirical comparisons finish before the exact model supplies a diagnostic comparison. At 35, 128 and 512 updates, N equals 595, 2,176 and 8,704 transitions. Refreshed and Veto each require one additional [policy evaluation](../../../../../../../../src/rl/mdp/_policy.rs) of 255 steps. Checked adds two evaluations of 256 steps. These are matched sample budgets with different computation costs. No timing claim follows.

## Results on Previously Unused Seeds

The [fixed plan](protocol.md) uses two initializations, three checkpoints, and three tasks per replay seed. Score each policy over 256 transitions at discount 0.95, from the designated reset state and uniformly over live states. Each endpoint contributes one sign per case with a 1e-9 tie tolerance. Sum 18 signs per seed. The sign of the sum gives that seed's vote. The [four primary tests](../../../../../../../../crates/bench/measurements/samples.md) (`primary.csv`) compare Refreshed with Frozen. All four yielded 32 favorable votes, with one-sided exact sign probabilities adjusted by Holm to 9.31e−10. This measures the frequency of favorable seed votes. Individual policies still lost return.

| Model | Start | Refreshed vs Frozen Wins / Losses / Ties | Frozen Below C | Refreshed Below C |
|---|---|---:|---:|---:|
| Original | Uniform | 379 / 21 / 176 | 215 | 85 |
| Original | Reset | 224 / 15 / 337 | 200 | 78 |
| Pooled | Uniform | 372 / 18 / 186 | 188 | 57 |
| Pooled | Reset | 211 / 14 / 351 | 172 | 52 |

Here are the reset losses relative to C by task. Each cell counts **Frozen → Refreshed** among 192 cases. Only the empirical models enter the primary tests.

| Task | Original | Pooled | Exact |
|---|---:|---:|---:|
| Lake | 81 → 38 | 58 → 23 | 25 → 0 |
| Inventory | 119 → 40 | 114 → 29 | 100 → 0 |
| Cliff | 0 → 0 | 0 → 0 | 0 → 0 |

Cliff also illustrates why the tie convention matters. In a [discovery case](../../../../../../../../crates/bench/measurements/samples.md) (`examples.csv`), letting the first maximum displace C lowered reset return from −10.73418 to −19.99996. Keeping C on ties prevented that loss. Both tie rules returned identical Inventory policies on the new panel.

### Where Protection Ends

For a discounted infinite-horizon Markov model with exact values, the greedy step against C improves or preserves C's return. The same argument against D compares only with D. A stationary rule can also fail at a finite deadline. With two decisions left, taking 0.1 now and then cashing out for 1 is worth 1.05 at discount 0.95. Always waiting earns only 0.195. The patch tests both examples. The library also supports [remaining-time guards](../../../../../../../../src/rl/mdp/_policy/_guard.rs) for time-dependent policies.

Checked never fell back on these new seeds. At update 35 for Inventory seed 7502108, the original model predicted a gain of at least 1.31540 in every state. Actual reset return fell from 9.77571 to 7.81739. A model-wide comparison cannot repair inaccurate transitions. These tasks have full observed state-action support. Missing support, partially observed tasks, and sampled search need separate tests. Keep this experiment outside the default learner.

## Reproduce

The [panel](../../../../../../../../crates/bench/measurements/index.md#burn-cpu-stability) includes every seed pair, D, S, and IDs into the [policy table](../../../../../../../../crates/bench/measurements/index.md#burn-cpu-stability). The `a` prefix precedes state-ordered action IDs, with `-` for terminals. The `model_losses` field lists policies whose estimated 256-step return falls below C in any state by more than 1e-9. The [regression counts](../../../../../../../../crates/bench/measurements/samples.md) (`regressions.csv`) distinguish that test from the true uniform and reset outcomes.

Run from the repository root. The [verifier](compare.py) uses standard-library Python 3.10 or later and the previous experiment's paired analysis. It also writes individual seed votes and task-by-checkpoint contrasts, including standard errors over replay seeds and worst cases.

```bash
set -euo pipefail
study=docs/performance/burn/cpu/stability/replay/guard/scope
out=$(mktemp -d)
python3 -BS "$study/compare.py" --out "$out/check"
for name in panel policies primary regressions; do
  cmp "$study/$name.csv" "$out/check/$name.csv"
done
```

For a new run use a disposable source copy and a separate Cargo target directory per copy. Apply the [replay patch](../../../../../../../../crates/bench/compare/training/q_guard/replay_guard.patch) first, then the [expansion patch](../../../../../../../../crates/bench/compare/training/q_guard/scope.patch). The archived CPU run used aarch64, Rust 1.100.1, the release profile, and one worker thread per fit. The network and optimizer follow the [original setup](../../README.md). New reductions can change near ties. Keep fresh results separate.

```bash
patches=crates/bench/compare/training/q_guard
git apply "$patches/replay_guard.patch"
git apply "$patches/scope.patch"
export CARGO_TARGET_DIR="$out/build" RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=(--locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example q_control)
cargo test "${args[@]}" problem::study
cargo build "${args[@]}"
bin="$CARGO_TARGET_DIR/release/examples/q_control"
export MCTS_GUARD_SCOPE=1

# Four targeted failures across three tasks.
{
  "$bin" --study 4502123 4502123 --holdout 6502123
  "$bin" --study 4502123 5502123 --holdout 6502123
  "$bin" --study 4502117 5502117 --holdout 6502117
  "$bin" --study 7502108 7502108 --holdout 9502108
} > "$out/examples.jsonl"
python3 -BS "$study/compare.py" "$out/examples.jsonl" --examples

run_scope_panel() {
  local first=$1
  for i in {0..31}; do
    for m in $((first+i)) $((first+1000000+i)); do
      "$bin" --study $((first+i)) "$m" --holdout $((first+2000000+i))
    done
  done
}
run_scope_panel 4502100 > "$out/discovery.jsonl"
python3 -BS "$study/compare.py" "$out/discovery.jsonl" --discovery --out "$out/old"
run_scope_panel 7502100 > "$out/replication.jsonl"
python3 -BS "$study/compare.py" "$out/replication.jsonl" --out "$out/new"
```
