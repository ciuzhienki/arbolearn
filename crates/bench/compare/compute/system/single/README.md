# When a Restart Leaves a Single Row

**At update 32 on Arm, rebuilding a one-row table changed both Adam moments and the online weights in all eight selected cases. Only one loss changed.** Neither network changed its greedy decisions on any stock level. The [original run](../window/README.md) stopped at a numerical mismatch. The [fresh timing study](../guarded/README.md) saw no single-row tables. Here we deliberately reproduced the relevant input shape on new Inventory trajectories.

## One Update from the Same Checkpoint

The [screen](../../../../measurements/samples.md) (`selection.tsv`) examined 35,707 consecutive seeds before training. We required batch size four, a 32-update span selected from the first two updates, and at least two distinct features in that span. Among 4,072 eligible first blocks, eight had a single distinct feature across the current and successor observations in update 32. We kept these eight and the first eight with two such features. In the table, a suffix of zero marks the 31,635 seeds that failed an eligibility condition. The screen stopped as soon as it had the required cases. These conditional counts do not estimate the frequency in general use.

We ran the ordinary CPU cursor to 31 completed updates, copying the target after 28. Before any branch ran, the two processors agreed on all 16 [starting states](../../../../measurements/samples.md) (`checks.txt`). The ordinary continuation also agreed between processors. Every restored branch used the same checkpoint and performed one update. The [case table](../../../../measurements/samples.md) (`cases.tsv`) reports agreement of the uninterrupted paths across processors in the columns ending in `_equal`. For each CPU, the column ending in `_differing` lists every branch with a recorded difference from that CPU's ordinary continuation. An empty field means none. The remaining per-CPU columns describe Suffix. The full [record files](records.sha256) retain each branch's actions, component counts, and state digest. The short check message summarizes the initial states and cursor restores.

| Arm Method | Table Used | Changed Gradients | Changed Weights | Changed Losses | Changed Decisions |
|---|---|---|---|---|---|
| Restart | Ordinary cursor | 0 | 0 | 0 | 0 |
| Suffix | Remaining update only | 8 | 8 | 1 | 0 |
| Guard | Discard single-row table and use cursor | 0 | 0 | 0 | 0 |
| Pad | Duplicate sole input and ignore second output | 0 | 0 | 0 | 0 |
| Whole | Rebuild entire original span | 0 | 0 | 0 | 0 |

Each row counts affected fits among eight single-row cases. For a singleton the [diagnostic](single.rs) builds the table, discards it, and passes `None` to the same update as Restart. Guard and Restart therefore agree by construction on these inputs. This checks the local dispatch and supplies no independent evidence about the [full guarded training loop](../guarded/README.md). [All methods](../../../../measurements/samples.md) (`updates.tsv`) agreed in all eight two-row controls. On x86-64 there were no differences in either group. In the failing Arm branch, predicted values changed in seven cases and training targets changed in two. Gradients changed in 35 to 412 coordinates per fit. Between one and eight of the 2,418 model parameters changed. The count includes a 13 by 127 hidden projection, a 127 by 5 action head, and both bias vectors. Checking only greedy actions or scalar losses can therefore miss a divergence.

## Isolating the Row Count

Before that update, we also took the first current feature vector and repeated it in a separate projection. This held the input bits, model bits, and output position fixed. The projection comparison reads only output row zero. It leaves the other row positions untested. Relative to four rows, the [single-row Arm computation](../../../../measurements/samples.md) (`projection.tsv`) changed the following numbers of coordinates across 16 cases.

| Network | Raw Products out of 2,032 | After Bias and ReLU out of 2,032 |
|---|---|---|
| Online | 720 | 226 |
| Target | 689 | 252 |

All tested groups of 2, 9, 10, 12, and 13 rows agreed with four rows in this check. The x86-64 single-row path agreed too. For all eight failing Arm suffixes, four times the changed online activation count in row zero equaled the changed count across the actual four training rows. The case table's `aarch64_projected` column gives this product of four and the row-zero difference count after ReLU. Divide by four to recover the row-zero count for each singleton case. The `aarch64_hidden` column gives the actual count in the training step. Both sum to 448. The training record lacks a coordinate mask, so this compares counts. We chose the row widths from the old shape change, the separate arithmetic example, and the minimal two-row remedy. We did not exhaust all possible widths or kernel thresholds.

With the records restored, run this check in their directory to recompute each count directly. The first and third entries in the projection list use one and four identical rows respectively.

```sh
python3 -BS - <<'PYTHON'
import json, lzma

with lzma.open("aarch64.jsonl.xz") as stream:
    for row in map(json.loads, stream):
        suffix = next(b for b in row["branches"] if b["name"] == "suffix")
        if suffix["built"] == 1:
            one, _, four, *_ = row["online"]["results"]
            changed = sum(a != b for a, b in zip(one["hidden"], four["hidden"], strict=True))
            assert changed * 4 == suffix["changes"]["hidden"]
            print(row["seed"], changed)
PYTHON
```

For each of the 16 inputs and both weight matrices, we selected the first dot product where separate rounding and a fused multiply-add gave different answers. The [exact arithmetic check](arithmetic.py) reconstructed both reductions from the saved operands. At the 32 selected coordinates, one per input and network, all one-row Arm results matched separate rounding. The calculation checks 32 of the 1,409 differing raw products. The other measured groups on Arm and all groups on x86-64 matched fused rounding. This tests the selected coordinates. We did not save the matrix operands for every column. In the [small fixture](../../../../measurements/samples.md) (`example.json`), the fused result is `3e3fb8f9` and the separately rounded result is `3e3fb8fa`, one binary32 step apart.

## Engineering Scope

Keep the fallback inside the experimental training path. Padding one distinct input to two adds one projected row per network. This first update requires both an online pass and a target refresh. Rebuilding the entire span also changes the row position and can require up to 13 distinct projections here. We did not measure the relative speed of these remedies. The evidence covers one update with known replay and at least four current and successor rows. It cannot establish which arithmetic operation first differed in the historical failure. It provides no guarantee for different kernels, widths, devices, longer trajectories, or tasks with a single live successor.

The [protocol](protocol.md) fixes the inputs and comparisons. Each processor used 16 prefixes of 31 updates and six continuations per prefix, for 592 updates. There was one separate development check per processor. Both runs used one training thread. The builds used Rust 1.101.0, Cargo 1.101.0, cargo-zigbuild 0.24.0, Zig 0.17.1, and the release profile with `cpu-fast,mlp-plan`. The processors were [HW1](../../../../measurements/hardware.md) and [HW4](../../../../measurements/hardware.md). The local Intel run shared its host with other work. No timing conclusion follows. See the [reproduction guide](reproduce.md) for offline checks and a fresh run.
