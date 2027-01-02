# Fewer Losses at the Cost of Fewer Wins

Two restrictions on [Escape](../README.md) passed both [planned checks](protocol.md) on fresh histories. Each produced fewer severe reset outcomes than Guard on the two noisiest laws at 96 calls. Both avoided every observed loss to Guard across the grid. Unrestricted Escape still had the highest mean return. These counts describe this sample and offer no safety guarantee.

**Fall** requires evidence that the original primitive itself fell. **Variation** enables Escape at 198 or more disagreements in 1,184 calibration draws. On these histories the five less noisy laws had at most 143 disagreements and the other two had at least 308. Variation consequently applied Escape on all the noisy cases and retained Guard elsewhere. A [new test near the threshold](gap/README.md) found 144 losses to Guard with Variation. Fall had none in that test.

## Paired Results

Each panel has 96 histories and 48,384 matched conditions, including 6,912 cases at 70% intended motion or one third with 96 calls. In that subset a severe outcome means expected return below −1,000 from reset. A loss means lower mean return across all 37 starts compared with Guard, using the full grid.

| Rule | Severe in Panel 1600 | Severe in Panel 1800 | Losses in Panel 1600 | Losses in Panel 1800 |
|---|---:|---:|---:|---:|
| Guard | 173 | 163 | 0 | 0 |
| Escape | 3 | 6 | 3,004 | 2,731 |
| Fall | 46 | 30 | 0 | 0 |
| Variation | 3 | 6 | 0 | 0 |

The 336 severe Guard cases shared 113 history and offset pairs. The nine remaining under Escape and Variation shared three. Fall retained 76 across 26 pairs. All 67 extra severe cases came from 70% intended motion. In these cases the retained action always returned the agent to reset. It cost 946.96 in expected reset return on average compared with Escape.

| Rule vs. Guard | Wins | Wins Given Up | Mean Return Change | Reset Return Change | Goal Rate | Fall Rate |
|---|---:|---:|---:|---:|---:|---:|
| Escape | 6,653 | 0 | +0.845 ± 0.056 | +9.65 ± 0.47 | 12.7752% | 2.3555% |
| Fall | 1,122 | 5,531 | +0.430 ± 0.046 | +4.20 ± 0.39 | 12.7750% | 2.4611% |
| Variation | 327 | 6,326 | +0.380 ± 0.045 | +3.30 ± 0.34 | 12.7750% | 2.4852% |

The table pools both panels. Each ± gives one paired standard error across history means. Goal and fall rates average over all starts. Guard achieved 12.7749% completion and 2.5248% probability of any fall. The rules used identical calls and averaged 123.08 probes per start.

## Staying at Reset

Fall blocked 19,654 substitutions at reset. In those cases the probability of never leaving reset during 64 steps averaged 86.17%, compared with 2.78% under Escape. Average reset return fell by 26.81 and completion dropped by 0.0192 percentage points. Variation blocked 20,449 substitutions. The corresponding probabilities were 86.71% and 3.14%, with a loss of 30.06 in return and 0.0186 percentage points in completion. These are conditional comparisons. Repeated falls can keep the agent at reset.

In the [full table](../../../../../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`), the `vs` column gives the candidate followed by the reference. The last eight columns always describe restrictions relative to Escape, including wins given up and losses avoided against Guard. The last five use only cases that blocked a substitution at reset. The table uses `NA` for an empty subset.

## Verification

The panels reuse the [Escape format](../README.md). Every observed change involved only state 36. Each restricted policy matched one complete stored policy. The [reviewer](review.py) recomputes both starting distributions by forward propagation if a restriction produces a mixed policy. A [unit test](test_review.py) exercises this branch. An [independent check](../../../../../forward.rs) verified all six scores of the 70,627 stored policies. Repeating the two panels on [HW1](../../../../../../../../../../../../crates/bench/measurements/hardware.md) took 112 seconds. The SHA-256 digests of both compressed files matched the x86-64 run.

Run from the repository root in Bash.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
work=$(mktemp -d)
rustc --edition 2024 -O "$d/../../../../../forward.rs" -o "$work/forward"
xz -dc "$d"/panel-*.csv.xz | "$work/forward" --expect 192
binary=$(cargo test --locked --release --example generalization --no-run --message-format=json |
  python3 -BS -c 'import json,sys; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="generalization"))')
bash "$d/sample.sh" "$binary" "$work/repeat"
for panel in "$work/repeat"/panel-*.csv.xz; do
  cmp <(xz -dc "$panel") <(xz -dc "$d/${panel##*/}")
done
```
