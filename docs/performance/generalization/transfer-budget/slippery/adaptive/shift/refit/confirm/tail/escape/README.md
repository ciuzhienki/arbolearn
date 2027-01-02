# Use a Unique Clean Exit

Escape reduced severe reset outcomes from 301 to 18 across 13,824 paired policies at 96 calls on the two noisiest laws. Counts fell from 144 to 9 and from 157 to 9 on the two fresh panels. The 301 cases shared 99 history and offset pairs. The remaining 18 shared six. No policy crossed the threshold in the opposite direction.

The [rule](protocol.md) keeps the search and spending decisions of [Guard](../README.md). When Adaptive selects a primitive that has never left its state safely in calibration or probes, Escape looks for a single primitive with a clean departure and no recorded falls. Only that unique candidate can replace the original choice. This costs no extra samples. Both methods averaged 123.17 probes per start across the grid.

## Results at Matched Cost

| Intended Motion | Calls | Severe Resets, Guard → Escape | Mean Return Change | Goal Change | Fall Change | Reset Return Change |
|---|---:|---:|---:|---:|---:|---:|
| 70% | 96 | 295 → 18 | +4.031 ± 0.526 | +0.0007 | −0.469 | +37.95 ± 3.97 |
| One third | 96 | 6 → 0 | +0.204 ± 0.181 | +0.0002 | −0.015 | +1.83 ± 1.29 |
| Both above | 768 | 0 → 0 | 0 | 0 | 0 | 0 |
| 90% to 100% | Both | 0 → 0 | +0.691 ± 0.041 | +0.0005 | −0.192 | +9.51 ± 0.42 |
| All seven laws | Both | 301 → 18 | +0.796 ± 0.051 | +0.0004 | −0.172 | +9.63 ± 0.46 |

The [table](../../../../../../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) covers 96,768 pairs in 192 histories. Each ± gives one paired standard error across history means. Goal and fall changes are percentage points over all 37 starts. From reset alone, the chance of a fall dropped from 8.79% to 5.45%. Expected reset return below −1,000 counts as severe. The six cases at one third came from only two history and offset pairs in the first panel. At 768 calls the two noisiest laws produced identical actions under both rules.

All 20,602 changed policies changed only at state 36, although the rule saw no coordinates. Disabling substitution always preserved Guard's choice. Across the grid Escape won 6,843 pairs, tied 84,459, and lost 5,466. All losses replaced left with up, including 5,463 on the five less noisy laws. A safe exit in a finite sample can still hide a fall. The worst paired loss at reset was 187.02.

All 18 remaining severe cases used 70% intended motion and kept down at reset. Twelve had no clean candidate. In six cases both up and left qualified. The observations did not identify one clear replacement. The results concern one cliff task with paid access to every state.

## Replay and Verification

The [diagnostic archive](../../../../../../../../../../../crates/bench/measurements/index.md#general-transfer-shift) covers the previous 371 severe cases at both caps. At 96 calls down and left each had 14 clean probes. Calibration had observed a fall on down in 275 cases. With 768 calls the first probe fall on down came on attempts 15 through 43. Each replay row gives history, offset, menu, law, cap, original choice, two masks, and four groups of action, calibration falls, probe count, and probe falls.

The [collector](../../../../../../../../../../../examples/generalization/escape.rs) appends a test module declaration after the original 8,187 bytes of `tail.rs`. The [source check](../../../../check_sources.py) verifies each version. The compressed panels reuse the previous pilot, menu, and alias formats. Each Guard row stores the offset, cap, 37 probe counts, two masks, physical commands, and six scores. Each mask has one hexadecimal digit per state. Bit positions represent up, right, down, and left in that order. The first mask records observed departures without a fall and the second records any fall. Whole states supply zero masks. A move row follows only for a changed policy.

The [independent check](../../../../forward.rs) verified all 69,702 stored policies. Repeating both panel collections on [HW1](../../../../../../../../../../../crates/bench/measurements/hardware.md) matched the x86-64 SHA-256 digests. Run from the repository root in Bash.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
work=$(mktemp -d)
rustc --edition 2024 -O "$d/../../../../forward.rs" -o "$work/forward"
xz -dc "$d"/panel-*.csv.xz | "$work/forward"
binary=$(cargo test --locked --release --example generalization --no-run --message-format=json |
  python3 -BS -c 'import json,sys; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="generalization"))')
cases=$(python3 -BS "$d/review.py" --cases)
ARBOLEARN_CASES="$cases" "$binary" --exact control::metered::risk::shift::correspondence::refit::tail::escape::prior \
  --ignored --nocapture --test-threads=1 | grep '^prior,' | cmp - <(xz -dc "$d/prior.csv.xz")
bash "$d/sample.sh" "$binary" "$work/repeat"
for panel in "$work/repeat"/panel-*.csv.xz; do
  cmp <(xz -dc "$panel") <(xz -dc "$d/${panel##*/}")
done
```
