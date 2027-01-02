# Correct the Arm value regression

The original [deployment check](deployment.md) found a 17.5% slowdown in one Arm value-only shape and an 8.4% slowdown in that readout overall. Check three fixes before deciding. No parameter fitting.

* Scan reads the integer count at the linked child in all three expectation paths. Skip writing the temporary weight for interior visits. Still scan all slots to compute the mass.
* Raw also derives that mass from the parent once it finds a link. Stop scanning for weights there. Read the first child directly if it accounts for all visits after the prediction.
* Single also stops on the first linked child at a twice-visited interior decision under ordinary non-visit rules. Keep the existing Elite guard.

The two references are the independent unmodified binary and the original point shortcut. Use the [same worker](plain.py) and frozen profiles. Check all outputs, including first versus warm label hashes, and retained bytes. A difference disqualifies an implementation until diagnosed. Failure to find any link must keep the original prediction even with a positive visit count.

## Selection

Run [visit_screen.py](visit_screen.py) on Arm with the existing development and validation worlds. Each binary gets two runs per phase, with order reversed on the second pass. Compare the sum of the eight warm timings for each cell against the original pre-shortcut implementation. To advance on both phases require a geometric mean visit ratio below 0.98, median wide visit ratio below 1.05 and overall geometric mean below 0.95. Select the lowest overall validation ratio among eligible arms. Runtime estimates on reused worlds are exploratory. Allow one new development revision only in response to a diagnosed defect or adverse control.

### Confirmation

Use two new 32-byte keys with commitments

```text
ecc7dec6ce631618877fdd8e7f94b703bdafee10c53239d77da1fbccf58ef637
6df36f0c47566656398396ada85068136da1ffad18ee18b45f3f39a5c341f63c
```

For each key and each of Arm, x86 and CUDA, compare the nominee to the original pre-shortcut library using [the same grouping](deploy.py) with `--fresh`. Use one device at a time, one CPU thread per run. Use the pre-registered deployment summaries. Across 12 groups, use the full sample range for simultaneous bounds on the point index, all tasks, visits and wide visits (six panels, four metrics, total error bound 48/4096 conditional on independent process pairs). The wide visits index takes a within-group geometric mean over the four worlds. Preserve all original groups. Record clocks and failed jobs. In each panel seek point and overall medians below 0.95 and upper limits below 1.05. For the two Arm visit endpoints seek medians below one and upper limits below 1.05. Inspect every repeated shape regression above 10% and 5 μs and order imbalance above ten points. No general conclusion about throughput of a full search follows. Confirm exactness independently on tiny and adversarial trees.

Allow up to three hours of one CPU for builds and tests on HW4, one hour on HW1 and two hours of exclusive GPU time including compilation and checks. Keep first and steady readings separate and include process cost. A hardware, import or instrumentation fault permits a clean restart with the same keys, saving failed records. No optimization based on holdouts.

### One corrective revision

All three candidates failed the Arm development and validation thresholds. The unmodified Arm object tests report versus tree layout before the hot expectation loop. The other builds test layout inside it. On the Raw arm move the slow exact and overflow recovery out of line and inline the ordinary expectation into the readout so the compiler sees its layout. This is the sole correction, called Lean. Replace `"single"` with `"lean"` in the screening driver for this new run. Reuse all previous limits. Run confirmation only on passing both development and validation. The three edited files in the separate candidate relative to Direct have these SHA-256 digests.

```text
211e157dee1e90069455011d9d22a18ac528d759e93c69f8365db20a3c4a319b  expectation.rs
5e92b4127484681a25a06e6afccdb5fabbd099d4417bafbe9aba7959ddaf0eea  revalue.rs
35d76fd7a925232ef29534eb8ef00dfddc750d6c043cba4c2e1a1eb1a85c8f8b  revalue/prior.rs
```

### SMT diagnostic after the first x86 panel

The first x86 panel crossed the simultaneous upper limit. The complete measurement checks ran on CPUs 10 through 12 through the end of panel A. CPU 12 shares a physical core with benchmark CPU 4. The second panel followed those checks. Keep the initial decision and all records.

Use [cohost.py](cohost.py) to measure the same two binaries and keys, with the sibling reserved or kept busy running the original reader. Use idle then busy on A and busy then idle on B. Give the load one completed group before timing. Drain it when the timed group finishes. No other job of this study may use CPUs 4 or 12 during this check. Allow 15 minutes. Apply the original limits descriptively in both conditions. A comparable ratio in both and higher absolute times with a competitor would support an explanation by *changing* contention. The replay has no independent seeds. No threshold or candidate changes.

### Independent x86 check with the sibling reserved

The four diagnostic panels passed with a steady load. Run two additional panels with the same binaries, grouping, limits, order and CPU 4. Reserve its sibling 12 throughout. Allow ten minutes for both. Only the conditional x86 claim on a reserved physical core can advance here. The first broad x86 failure remains in the result. Apply the same sample ranges over this additional eight-endpoint family (miss bound 16/4096 before dependence). Keys committed before launch

```text
361d11b69e383bfa8232acbccd44c0f5b233ad259995937d42268dc2ad78bedd
2f6c1d3bbc79d392f41099763a7f7f57732f1e511c2ea95f4403796d49ee64aa
```
