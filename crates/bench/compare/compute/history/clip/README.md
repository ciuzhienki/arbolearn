# Clipping Double DQN with Historical Targets

**Keep the current defaults and stop this recipe.** A cap based on past training targets improved early return against a matched warm start on short contracts. The improvement disappeared by the second stop. A fixed cap from the task's payment limits performed about as well. Most harmful changes occurred when the forecast was still inside those limits.

The [protocol](protocol.md) tests the clipping rule from [TD7](https://github.com/sfujim/TD7/blob/main/TD7.py#L231-L245) in discrete Double DQN. Each contract has an observed grade. The learner can cash out or pay to enter a project with two uncertain payments. Replay omits continuation for half the grades at the second decision. All policies are evaluated at every grade using the exact payment law. Training sees the grade and sampled payments. One online MLP serves each policy. This screen covers one small task and one learning rate for the matched arms.

## Matched Histories

Across 12 development histories the native learner averaged 0.209603, 0.209844, and 0.207432 with copy periods of 7, 14, and 28. The [selected period](../../../../measurements/samples.md) (`summary.tsv`) was 14. Optimal play returns 0.210387. The development gap of 0.000543 set a practical margin of 0.000200. In the first 16 screening histories, 15 had a changed label and 2,184 of 68,352 live labels changed after the warm start. That met the expansion rule. All 48 histories remain in the results.

| Arm | Training | Mean at 96 | Mean at 192 |
| --- | --- | ---: | ---: |
| N | Native Double DQN | 0.209000 | 0.210236 |
| W | Immediate rewards for 14 updates, then unbounded backups | 0.209181 | 0.210236 |
| C | Same start, then cumulative historical bounds | 0.209724 | 0.210205 |
| S | Same start, then fixed bounds from payment caps | 0.209663 | 0.210205 |
| D | Public defaults with the task discount | 0.181530 | 0.180599 |

[Every arm](../../../../measurements/samples.md) (`policies.tsv`) used the same initialization and replay within a history. N, W, C, and S shared Adam at 0.004 and the selected period. D used 0.001 and 100 updates per copy. It bootstrapped with the initial target through step 96 and made only one copy by step 192. This background comparison changes the whole recipe.

The [paired differences](../../../../measurements/samples.md) (`pairs.tsv`) subtract the indicated control from C. The approximate normal intervals use a 95% family level across eight means including D. These are exploratory estimates after selection on clipping activity.

| Step | Control | Difference | Adjusted Interval | Worst Difference |
| ---: | --- | ---: | --- | ---: |
| 96 | W | +0.000542 | [+0.000158, +0.000926] | −0.001446 |
| 96 | N | +0.000723 | [−0.001071, +0.002518] | −0.002894 |
| 96 | S | +0.000060 | [−0.000227, +0.000348] | −0.002894 |
| 192 | W | −0.000030 | [−0.000113, +0.000052] | −0.001448 |
| 192 | N | −0.000030 | [−0.000174, +0.000114] | −0.001449 |
| 192 | S | 0 | [0, 0] | 0 |

The early difference against W exceeded the exploratory threshold, though the adjusted interval also includes smaller gains. On the 32 additional histories this difference was +0.000452 with interval [−0.000032, +0.000936]. One large gain dominated the early comparison with N. In history 32 C reached the optimum while N received 0.18. As a descriptive sensitivity check, excluding that single pair gives +0.000092. All decisions use the full sample.

Only three of six comparisons passed the [screen](../../../../measurements/samples.md) (`summary.tsv`). There was little headroom at step 192. Even optimal play could gain only 0.000151 over W or N on average, below the committed margin. The late screen cannot resolve smaller gains. C and S gave equal late returns in all histories, though they sometimes chose different actions. An interval of zero width here describes the observed ties. It gives no population guarantee.

No C loss reached 0.02 against any control. With 48 independent observations and no selection, zero events would still allow risk up to 6.05% at one-sided 95% confidence. For the 32 histories unaffected by the activity filter the corresponding bound is 8.94% per comparison.

## Which Forecasts Changed?

C keeps the running minimum and maximum of complete labels. Its two published limits start at zero and change only on target copies. On [45 of 48 histories](../../../../measurements/samples.md) (`first.tsv`) C and W eventually differed. Among those histories the median first changed label and loss both came at update 15. The median first different greedy root action came at update 31.

Across 205,056 live backups after warm start, C changed 6,496 labels. The [error audit](../../../../measurements/samples.md) (`mechanism.tsv`) compares the original and bounded labels with the observed reward plus the discounted true continuation. For the action actually selected online, 5,870 changes helped and 626 hurt. Total absolute error on the changed rows fell from 506.06 to 324.64. In 1,152 cases the selected action's true value was outside the published bounds. Against the best available action, 5,567 changes helped and 929 hurt. The two references differ when the online selector is wrong. These repeated rows are diagnostics within histories.

A further descriptive split uses the fixed support on C's own path. The next value has a conservative range of [0, 0.39] on entry and [0, 0.20] on continuation. Of 5,011 changed scores outside the support, 14 increased the selected action's error. Of 1,485 changed scores inside it, 612 increased error. This accounts for 97.8% of the harmful changes. A historical maximum can cut off an accurate forecast for an unfamiliar choice. The split does not predict which rows would occur after training S.

## Work

At step 192 each arm had trained on 13,824 current rows. N and D made 192 calls to each successor network. W, C, and S each made 178 calls per network because the first 14 updates skipped both projections. These savings come from the shared warm start. All three made 178 label reads and 192 return uploads. The [logical counts](../../../../measurements/samples.md) (`traffic.tsv`) correspond to 12,816 float32 labels read and 13,824 supplied per history. C adds four float32 scalars to the learner and leaves the deployed model unchanged.

[Median training times](../../../../measurements/samples.md) (`costs.tsv`) through update 192 were 73.94 ms for N, 75.09 ms for W, 76.20 ms for C, and 75.87 ms for S. C had 11,616 additional diagnostic rows. Diagnostic queries ran outside the training timer and could affect caches. Each stop used one policy call for 32 rows. Host contention and the short timers limit speed comparisons.

Collection used four single-threaded processes on Linux x86-64 with [HW3](../../../../measurements/hardware.md), glibc 2.39, and Python 3.13.18. Each history ran in a fresh process. The worker used Rust 1.101.0 and the default CPU features of Burn 0.22.1 in a locked offline release build. Development, initial screening, and expansion took 0.96, 1.92, and 3.77 seconds respectively. The full collection took 6.73 seconds including 22.95 child CPU seconds and 1.86 coordinator CPU seconds.

## Verification

The [commitments](../../../../measurements/samples.md) (`lock.tsv`) cover the seeds, program, and exact plan before development. The [reader](check_clip.py) regenerates the payment bits and coverage masks. It recomputes all C bounds from complete labels and checks publication at the specified copies. Independent pre-update queries select the first legal online winner and inspect its frozen score. For each live row after the warm start, the reader compares both the original and directly clipped float32 backups with the recorded labels.

On a separate synthetic history, the native update and a return through the host produced the same loss bits and exported online and frozen parameters at every step. A C checkpoint plus four float32 values taken at step 17 gave the same subsequent observations as uninterrupted training. This is one recovery example. A real application would also retain stream position and the training recipe. No additional public learner option was introduced.

From the repository root run the analytical checks. With the measured source snapshot and the three archived files restored, compare all records with the published tables.

```sh
g=crates/bench/compare/compute/history/clip
python3 -BS "$g/test_clip.py"
python3 -BS "$g/study_clip.py" --records "$g/records"
```

For fresh training use the same snapshot and a populated offline Cargo cache. Executable digests, compressed bytes, and timings may vary. The uncompressed observations and other tables must agree.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/clip-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -BS "$g/build_clip.py" "$w/build"
python3 -BS "$g/test_clip.py" --worker "$w/build/worker"
python3 -BS "$g/study_clip.py" --build "$w/build" --workers 4 --records "$w/records" --retrained
```

The following optional check reproduces the additional split by payment support from the archived records. Each result gives the number changed and the number harmed.

```sh
python3 -BS - "$g" <<'PY'
import gzip, json, sys
from pathlib import Path

g = Path(sys.argv[1])
sys.path.insert(0, str(g))
from check_clip import live, single
from collect import arm, unpack

counts = {"inside": [0, 0], "outside": [0, 0]}
for line in gzip.open(g / "records/screen.jsonl.gz"):
    req, out = json.loads(line)
    if not req["period"]:
        continue
    c = arm(out, "C")
    steps = zip(c["labels"], c["probes"], out["payments"][c["h"]:], strict=True)
    for labels, probes, paid in steps:
        rows = live(out["mask"], paid)
        for (a, b), (choice, q), (kind, x, reward) in zip(labels, probes, rows, strict=True):
            if a == b:
                continue
            last = kind == "continue"
            inside = 0 <= unpack(q) <= single(0.20 if last else 0.39)
            value = 0.20 * x if last else (0.39 * x if choice else 0.08)
            ref = reward + 0.95 * value
            row = counts["inside" if inside else "outside"]
            row[0] += 1
            row[1] += abs(unpack(b) - ref) > abs(unpack(a) - ref) + 1e-10
print(counts)
PY
```
