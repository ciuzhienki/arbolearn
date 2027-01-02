# Inventory Restart Trace

**The first observed training difference occurred at update 32.** After 31 updates, restarting the two-update rule left one distinct input for the next projection. Duplicating that input and reading only the first output restored the entire observed numerical trajectory. This held on one Arm replay of the [previously failed Inventory case](../window/README.md). The original timing study remains stopped.

## Which Restart Mattered

The [retrospective protocol](protocol.md) fixed seed 126228760 on Mix, all 384 updates, and every subset of three restarts. The regular Cursor, uninterrupted Pair, and Pair with all three restarts reproduced the historical [loss and final state digests](../../../../measurements/samples.md) (`../window/mismatch.tsv`). Their instrumented counterparts agreed with these controls on the two digests and both final policies. The original experiment saved no intermediate states. The first difference reported here belongs to this reproduction.

The [layout table](../../../../measurements/samples.md) (`cases.tsv`) numbers the restart combinations from 0 to 7. Bits 1, 2, and 4 select restarts after updates 31, 196, and 289 respectively. Mode 8 is Cursor. Mode 9 keeps all three restarts and pads the singleton to two rows. All [diagnostic conditions](../../../../measurements/samples.md) (`checks.tsv`) held.

| Modes | Projection Rows at Update 32 | Target Refresh for This Input | Observed Numerical Result |
| --- | ---: | ---: | --- |
| 0, 2, 4, 6 | 10 | 29 | Equal to uninterrupted Pair |
| 1, 3, 5, 7 | 1 | 32 | Equal to interrupted Pair |
| 8 | No table | No cache | Agreed on every common field |
| 9 | 2 | 32 | Equal to uninterrupted Pair |

The second restart changed 13 rows to 12. The last restart kept nine rows but changed their order. Neither changed the numerical group for any setting of the other two bits. The reader reconstructed all input layouts and checked their digests separately from numerical agreement. These are dependent contrasts on one trajectory. They provide no frequency estimate, independent replication, or performance comparison.

## Where the Numbers Changed

The [component comparisons](../../../../measurements/samples.md) (`changes.tsv`) report the first differing update and number of updates with any difference. A zero first index means no observed difference. Comparing mode 7 with mode 0 gives the following results.

| Field | First Difference | Updates with a Difference |
| --- | ---: | ---: |
| Online hidden activations | 32 | 352 |
| Chosen predictions | 32 | 322 |
| Loss slopes | 32 | 286 |
| Gradient, each Adam moment, and online parameters | 32 | 353 each |
| Scalar loss | 50 | 250 |
| Target parameters | 56 | 329 |
| Training labels | 57 | 284 |

All current and successor inputs at update 32 represented stock zero. The [rounding comparison](../../../../measurements/samples.md) (`rounding.tsv`) found 15 changed activations out of 127 in each of the four online rows. All four read the same projected row in the indexed fits. The target projection changed in 16 of 127 coordinates. At these differing coordinates, a dot product with separately rounded products matched the singleton. A fused product and sum matched the ten-row and padded paths. The remaining coordinates matched both calculations after bias and ReLU. These exact rational checks cover the observed activations. Different reduction orders or intermediate values can give the same final bits.

The [independent score reconstruction](../../../../measurements/samples.md) (`readout.tsv`) matched all nine indexed traces bit for bit at update 32. Three of four predictions and two slopes differed between modes 0 and 7. All four labels and the scalar loss stayed equal. Crossing the observed online and target activations offline left the labels unchanged in both combinations. The reconstructed selector chose action zero for each row. This check uses the common state through update 31. It does not measure the separate effects of training with each network changed.

The target copy at update 56 carried the weight difference forward. The next update produced the first differing training labels. At the end, 1,997 online and 2,004 target parameters out of 2,418 differed. Yet all ten traces agreed on the online decisions and separately on the target decisions at all 13 stock levels. Run this check in the restored records directory to count differing binary32 words in the saved terminal arrays, in order of first moment, second moment, online parameters, and target parameters.

```sh
python3 -BS - <<'PYTHON'
import json, lzma, struct

with lzma.open("aarch64.json.xz") as stream:
    traces = json.load(stream)["traces"]
left, right = (traces[m]["tensors"]["final"] for m in (0, 7))
for a, b in zip(left, right, strict=True):
    words = [struct.unpack("<2418I", bytes.fromhex(item)) for item in (a, b)]
    print(sum(x != y for x, y in zip(*words, strict=True)))
PYTHON
```

## Engineering Decision

Keep Cursor as the default and the [singleton fallback](../guarded/README.md) inside the experimental index. For an immutable replay, another option is to rebuild the original span on recovery, retaining its projection width and row order. Both changes can stay private to the table builder. Padding provided a useful intervention on this case. Its cost and behavior on other shapes need separate checks.

The [restart helper](../window/index.rs) compared online weights, target weights, both Adam moments, the optimizer clock, replay position, and exported models immediately before and after every restart. These checks passed. The recorded update counts also matched throughout. This argues against missing optimizer state as an explanation. The intervention kept the restart, original feature bits, row-zero gather, and target refresh step fixed. It changed width and storage together, on both networks. The [matrix example](../window/README.md#why-one-row-matters) and [single-update checks](../single/README.md) support a shape-dependent change in rounding. We did not trace kernel dispatch, addresses, or individual machine instructions. These observations cannot isolate implementation choice from memory layout or show that all single-row projections are unsafe.

## Work and Verification

Three original fits and ten traces cost 4,992 updates, 169 target copies, and 18 checked restarts. The complete collector, including its child processes, streaming checksums, and compression, took 0.825 seconds of wall time and 0.824 CPU seconds on one pinned Arm core. This excludes compilation and transfer. The processor reported [HW1](../../../../measurements/hardware.md) with glibc 2.43 and Python 3.14.4. The warm build took 111.33 seconds of wall time and 188.38 CPU seconds on two logical processors. An earlier manifest check stopped before compilation because its private copy lacked validation examples. It took another 1.25 seconds of wall time and 0.57 CPU seconds. These are operational costs with an existing dependency cache.

The build used Rust and Cargo 1.101.0, cargo-zigbuild 0.24.0, Zig 0.17.1, and the locked release profile with `cpu-fast,mlp-plan`. The [compressed record](records.sha256) holds 299,556 bytes. Separate copies regenerated identical summaries with Python 3.12 and 3.15. The [reproduction guide](reproduce.md) separates ten ordinary synthetic checks, review of the compressed record, and an independent replay from source.
