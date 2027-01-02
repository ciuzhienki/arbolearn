# Local Evidence Prevented Rare Repeated Falls

At 99% intended motion and 96 calls, Guard cut the count of policies with expected reset return below −1,000 from 18 to zero on two fresh panels. It cost 0.086 ± 0.025 in mean return across the full grid compared with the [revised rule](../protocol.md). Guard uses Adaptive at a state if any primitive fell at least four times in eight calibration draws. It keeps the revised rule elsewhere. This uses the same 1,184 setup draws and online caps.

## Why the Search Missed the Risk

The [replay](../../../../../../../../../../crates/bench/measurements/index.md#general-transfer-shift) covers 13 prior losses from five history and offset pairs, (443, 10), (444, 1), (449, 4), (493, 6), and (629, 8). None offered a skill at reset. Whole completed one visit per direction, with zero first-step or whole-command falls on all four. All candidates survived. Full, Any, and Whole chose right. Calibration had recorded eight falls in eight right moves in the first four histories and seven in the last. Adaptive probed up, right, down, and left 14, 1, 14, and 14 times. Its only fall came on the right move. Two complete simulations and five calls in a partial simulation spent the remaining 53 calls. Adaptive chose down.

## Independent Results

The [protocol](protocol.md) fixes 192 fresh histories, 12 offsets, seven laws, two caps, and three menus. Each primary panel has 3,456 comparisons. The revised rule had 15 severe reset outcomes in the first panel and three in the second, concentrated in five and one history and offset pairs respectively. Guard had none in either panel. The worst reset return rose from −5,525.54 to −95.68. This test measures repeated penalties. The probability of any fall can still rise.

| Guard vs. Reference | Mean Return | Goal Change | Fall Change | Reset Return | Reset Goal | Reset Fall |
|---|---:|---:|---:|---:|---:|---:|
| Revised at 99%, 96 calls | −0.392 ± 0.328 | −1.367 | +0.324 | +13.707 ± 5.725 | −0.0015 | +0.119 |
| Revised across all conditions | −0.086 ± 0.025 | −0.194 | +0.023 | +0.979 ± 0.409 | −0.0011 | +0.008 |
| Adaptive across all conditions | +0.397 ± 0.014 | +0.630 | −0.023 | +0.022 ± 0.007 | −0.0016 | −0.021 |

Probability changes are percentage points. Mean return weights all 37 starts equally. Reset starts at state 36. Each ± gives one paired standard error over history means. Against Adaptive, the two panels gained 0.381 and 0.414 in mean return. The pooled normal 95% interval was [0.371, 0.424]. The [table](../../../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) includes all 96,768 pairs. Against the revised rule, mean return dropped by 0.055 for primitives, 0.086 for skills from successful episodes, and 0.117 for skills from all episodes. Guard spent 123.17 probes per start on average, compared with 116.73 for the revised rule and 142.00 for Adaptive.

## Remaining Failures

All three rules agreed in the two noisiest environments. With 96 calls, severe reset outcomes remained at 70% intended motion (347) and one third (24). All 371 chose down at reset with no skill on offer. The first step fell with probability 15% or one third. Each outcome returned control to the same state, giving expected returns of −1,014.4 and −2,176 over 64 steps. The primitive menu also failed on 370 of those 371 matched seeds. With 768 calls all 371 chose left and avoided falls from reset.

A follow-up replay found 14 probes each for down and left with no falls at 96 calls. In 353 cases a single alternative had a clean exit and no observed falls. In nine cases both directions stayed in place on all eight calibration draws and 14 probes. The [follow-up study](escape/README.md) tests how far the available evidence can help at fixed cost.

## Reproduce

The [collector](../../../../../../../../../../examples/generalization/tail.rs) adds a test module after the original 7,198 bytes of `refit.rs`. The [source check](../../../check_sources.py) preserves the earlier digest. The archived pilot stores the history, law index, disagreements, and maximum calibration fall count at each state. Each distinct menu records its initiation mask and internal commands. Adaptive rows give offset, cap, probe counts by state, 37 physical commands, and the six scores in table order. Whole and Guard rows store commands and scores when needed. The [reviewer](review.py) reconstructs implicit choices and probe costs, including identical actions with different costs.

Each replay row gives history, offset, menu, direction, calibration falls, and three triples of visits, first-step falls, and whole-command falls for full search, Adaptive probes, and Adaptive search. The last five fields give discarded calls for both searches, the Whole fallback flag, and the two selected directions. Physical directions use 0 through 3 for up, right, down, and left.

Run from the repository root in Bash. The independent [forward check](../../../forward.rs) covers all 81,070 stored policies. Repeating the collection on [HW1](../../../../../../../../../../crates/bench/measurements/hardware.md) matched the x86-64 SHA-256 digests for both compressed panels and the replay file.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
work=$(mktemp -d)
rustc --edition 2024 -O "$d/../../../forward.rs" -o "$work/forward"
xz -dc "$d"/panel-*.csv.xz | "$work/forward"
binary=$(cargo test --locked --release --example generalization --no-run --message-format=json |
  python3 -BS -c 'import json,sys; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="generalization"))')
bash "$d/sample.sh" "$binary" "$work/repeat"
cmp "$work/repeat/replay.csv" "$d/replay.csv"
for panel in "$work/repeat"/panel-*.csv.xz; do
  cmp <(xz -dc "$panel") <(xz -dc "$d/${panel##*/}")
done
```
