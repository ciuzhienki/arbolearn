# Replay Checks for a Frozen Q Policy

This [research patch](replay_guard.patch) adds `--study DATA_SEED MODEL_SEED --holdout HOLDOUT_SEED` to the CPU `q_control` example in a disposable source copy. It compares greedy Q, single-step empirical search, three policy checks, and a pooled replay control. It reuses the example's training stream, the finite MDP evaluator, and `root::guard_policy`. No timing worker or default learner changes.

The [experiment report](../../../../../docs/performance/burn/cpu/stability/replay/guard/README.md) contains the fixed protocol, exact build and reproduction commands, two failure cases, and the archive verifier. Use a fresh `CARGO_TARGET_DIR` for each source copy. Apply from the repository root with `git apply crates/bench/compare/training/q_guard/replay_guard.patch` only in the copy used for this experiment.

## Diagnosing Frozen Proposals

Apply [attribution.patch](attribution.patch) after the replay patch. Set `MCTS_GUARD_AUDIT=1` and leave `MCTS_GUARD_SCOPE` unset to export the [root and leaf comparison](../../../../../docs/performance/burn/cpu/stability/replay/guard/attribution/README.md). The exporter checks the original decisions against the replay archive before comparing alternative score inputs.

## Widening an Accepted Policy

Apply [scope.patch](scope.patch) after the replay patch. Set `MCTS_GUARD_SCOPE=1` when running `--study` with a holdout to compare frozen and refreshed continuations over the same expanded action set. Leave the variable unset for the original experiment. The [widening study](../../../../../docs/performance/burn/cpu/stability/replay/guard/scope/README.md) includes exact counterexamples, four targeted regressions and a replication on 32 new replay seeds.
