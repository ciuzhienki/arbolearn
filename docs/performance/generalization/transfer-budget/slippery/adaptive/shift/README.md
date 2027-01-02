# Transfer on a Slippery Cliff

An automatically matched skill improved mean return by 2.41 ± 0.09 over the hand-coded mapping and by 5.26 ± 0.09 over primitives alone. Both differences use the same local [Adaptive rule](../README.md). The biggest benefit came from moving the skill away from the cliff when slips were moderately frequent.

All 512 source episodes reached the goal. Despite different histories, both source regimes discovered the same command and the same ten starting states. The experiment tests remapping one skill across label permutations and dynamics. A [follow-up](refit/README.md) includes timeouts and empty fits.

## Matching a Route

The [matcher](../../../../../../../examples/generalization/correspondence.rs) receives a shuffled graph of sampled transitions, the reset signal, and the goal signal. It looks for a route of the demonstrated length that makes progress under one common action. It penalizes observed falls. The search itself uses only the resulting command and its own online calls. Matching costs 1,184 sampled transitions per target fit, even if we later reuse it for many decisions. The method assumes access to every state and a simple chain in the source task. It can only match a command with one common direction. The eight samples per action can miss rare outcomes.

| Intended Motion | Same Menu as Manual | Return Change vs. Manual | Goal Change vs. Manual | Return Change vs. Primitives |
|---|---:|---:|---:|---:|
| 100% | 64/64 | 0 | 0 | +11.09 |
| 99% | 38/64 | +0.53 | +1.08 pp | +5.20 |
| 90% | 0/64 | +7.13 | +12.15 pp | +6.39 |
| 70% | 0/64 | +4.20 | +10.27 pp | +3.89 |
| One third | 0/64 | +0.20 | +1.07 pp | −0.27 |

Goal changes are percentage points. Each row pools the two online caps. At one third, the learned menu lost return to the primitive menu on 40 of 64 history means and raised the chance of a fall by 0.50 percentage points. Across all five laws, it beat the shuffled identity mapping by 5.62 ± 0.19 in return. All ± values give one paired standard error across histories. Raw scores, including the separate reset results, are in the [table](../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`).

## When Are Extra Risk Probes Worthwhile?

The [protocol](protocol.md) fixes the 64 histories, 56 search seeds per history, four menus, and 96 or 768 calls per start. In each of the following rows there are 28,672 paired policies. A loss means lower mean return over the 37 live starts. Full uses all calls for UCT. Any excludes commands with observed first-step falls. Uniform probes every command in turn. Adaptive concentrates probes where clean observations still leave uncertainty.

| Intended Motion | Adaptive vs. Full | Losses vs. Full | Adaptive vs. Any | Adaptive vs. Uniform | Adaptive Goal | Adaptive Fall |
|---|---:|---:|---:|---:|---:|---:|
| 100% | +20.33 | 12,268 | −3.73 | +0.06 | 17.39% | 0% |
| 99% | +21.98 | 17,230 | −4.78 | +0.13 | 12.68% | 2.06% |
| 90% | +58.22 | 6,608 | +16.21 | +1.21 | 15.44% | 4.64% |
| 70% | +181.03 | 457 | +102.09 | +3.57 | 17.77% | 2.73% |
| One third | +462.12 | 33 | +279.31 | +2.22 | 20.83% | 0.64% |

Across 143,360 pairs Adaptive gained 148.74 ± 1.72 over Full. Its chance of at least one fall dropped from 25.88% to 2.01%, while its completion probability fell from 20.93% to 16.82%. Avoiding repeated penalties can raise mean return even on a majority of losing pairs. Of 36,596 losses, 29,498 were on the two least slippery laws. At one third there were 33 losses including 28 with the learned menu. The [earlier zero count](../README.md) covered fewer seeds and a different fixed option.

## Reproduce

The [collector](collect.py) saves 573,440 frozen policies. The four `histories-*.csv.xz` files start at 100, 116, 132, and 148. Each source row stores the history, motion probability, visit budget, episode and success counts, and two inference counts. A menu row supplies the law index in table order, method, initiation mask, and internal actions. Directions run from zero through three in up, right, down, left order. A dash releases control. Each policy row stores the search offset, cap, readout index in Full, Any, Uniform, Adaptive order, probe total, 37 physical choices including option 4, and the three scores for all starts followed by reset.

The [reviewer](review.py) checks every choice, equal menus, costs, and score ranges. It compares Rust's backward evaluation with a separate [forward calculation](policies.py) for 2,560 policies spanning every history, law, menu, and cap. Use `--all` for a slower check of every score. The [original source manifest](collector.sha256) predates the two-line declaration of the follow-up module at the end of `correspondence.rs`. The [updated manifest](refit/collector.sha256) includes that declaration and the separate follow-up collector.

A separate [Rust verifier](forward.rs) propagates state mass forward for both the live-state mixture and reset, tracking time inside a skill and whether a fall has occurred. It checks all fifteen policy archives including the [tail study](refit/confirm/tail/README.md), [clean exits](refit/confirm/tail/escape/README.md), and [conservative rules](refit/confirm/tail/escape/filters/README.md). Across 928 histories it recomputed six scores for 1,129,687 policies and checked 701,737 references or reused decisions. The largest absolute error was 5.10 × 10⁻¹⁰ or less. The original evaluator works backwards.

Run from the repository root with Bash. The [source check](check_sources.py) verifies each historical prefix and the exact declarations added by later studies. The collection command takes a new directory for output.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift
(cd "$d" && sha256sum -c records.sha256 && sha256sum -c protocol.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
python3 -BS "$d/check_sources.py"
work=$(mktemp -d)
rustc --edition 2024 -O "$d/forward.rs" -o "$work/forward"
xz -dc "$d"/histories-*.csv.xz "$d"/refit/outcomes.csv.xz \
  "$d"/refit/confirm/panel-*.csv.xz "$d"/refit/confirm/tail/panel-*.csv.xz \
  "$d"/refit/confirm/tail/escape/panel-*.csv.xz \
  "$d"/refit/confirm/tail/escape/filters/panel-*.csv.xz | "$work/forward" --expect 928
binary=$(cargo test --locked --release --example generalization --no-run --message-format=json |
  python3 -BS -c 'import json,sys; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="generalization"))')
out=$(mktemp -d)
python3 -BS "$d/collect.py" "$binary" "$out" --jobs 4
for panel in "$out"/*.csv.xz; do
  cmp <(xz -dc "$panel") <(xz -dc "$d/${panel##*/}")
done
```
