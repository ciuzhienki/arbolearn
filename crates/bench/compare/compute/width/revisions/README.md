# Which Search Decisions Changed?

Five disagreements on the same local CPU are reproducible consequences of two library changes. Comparing the source used by two **new** runs can miss a difference from the archived worker. Compare with the source exported for each measured study. Keep both corrections and keep the old acceptance checks intact.

## Fixed Jobs

The [collector](diagnose.py) obtains verified inputs and the exact original sources separately. It builds a worker in another directory. Only that worker gets a named, verified revision. The original programs still derive the jobs and validate the locks. In particular, `defaults` always uses the archived development results to select the blind jobs. Allowing a changed worker to select them again can fail the selection lock before a paired comparison is possible.

- [Sum](../../../../measurements/sum.patch) changes which uses of a constant sum are safe in proofs and tie pruning. A total that holds at terminals can be lost when chance coordinates are rounded independently. The [counterexamples](../../../../../../src/search/_bounds/_sum_tests.rs) cover the reason for the restriction.
- [Constant](../constant/README.md) preserves the exact return when the values being averaged are identical. One rounded mean can change an elimination.

Apply each intervention to the same baseline. The table counts any difference in a decision's non-clock fields, with the subset that changed a choice in the next column. For `recommend` the choice contains all six readouts. The other studies have one action per decision. The original collection commands also passed their own strict checks with the historical library.

| Study | Decisions | Changed | Choices | Sufficient Revision | Strict Rerun Seconds |
|---|---:|---:|---:|---|---:|
| defaults | 355,343 | 20 | 12 | Constant | 190.09 |
| recommend | 26,871 | 14 | 0 | Constant | 88.39 |
| siblings | 292,864 | 11 | 1 | Sum | 319.41 |
| barriers | 9,984 | 16 | 3 | Both | 111.10 |
| backups | 256,000 | 10 | 3 | Sum | 292.90 |

Sum alone changed zero rows for `defaults` and `recommend`. For `barriers` it changed 15 rows including two moves. Constant alone changed one different row and move. In `siblings`, the only changed move was 18 to 13 at line 49,897 of `b.tsv.gz`, with 128 visits and `G16`. All eleven changed rows were in Dots and Boxes. No evidence of run-to-run instability is needed to explain these differences.

The [comparison](rows.py) removes each original reader's timing fields and keeps the other columns in order. Mismatched keys, task headers, model records, incomplete rows, and missing panels fail. It prints the original file, one-based line, decision key, both choices, and changed zero-based columns. The last line gives counts and SHA-256 digests. Sort the gzip files by filename. For each file, feed its name without the directory, a zero byte, and its projected tab-separated lines with LF endings into the same hash. The full digests below matched the earlier local rerun files for `siblings`, `barriers`, and `backups`. For `defaults` and `recommend` the comparison used a fresh copy of the checkout library at revision `8bfbf8d9`. The `siblings` checkout comparison agreed too.

| Study | Archive | Isolated Change |
|---|---|---|
| defaults | `4d13e5c7c8ab0314f0008acd68eba1412a8612915c0721a29416d6568a87d7b4` | `a9762af6df068eb8159130b680bac7e8b2530cf44ee6988ff3cf09f4391722b7` |
| recommend | `6da6ba450fbf192a34cb749441d81e15b91b7e4cfb1d1e397d33d7c2e613010d` | `4ee019e148a0af39163fcbd732aff9c9ef75cca05e5944387999449824882c5c` |
| siblings | `2ae3e901ca58f753e97d26fa0a87a8bd36f39af75762bae5487aaa7fa511d1cc` | `b93ec631ff54e5dbdd00b7f3b8caceafdcc581e9d8900e359e38974d05b9f167` |
| barriers | `673d817935e89deea73700d9dca596b72b3ace69987cf4582f78da39dc653276` | `efcc0356ce53db88a9df78ec56f85dcfb0f973a80e03c51c078aca0e9dcabaa8` |
| backups | `2c6025444f124dd36775c01504fb50c0e7a396b00c1c72b3c9e10c7eb5d36103` | `b1d7e766680f58a611e534f5bddc1b48fecf18f466e145dc69902c88a4ee4a02` |

We repeated all five `--variant checkout` comparisons after the library changes in this round. The full projections reproduced both columns of hashes. The 941,062 decisions included 71 changed rows, of which 19 had a different choice. These are counts across different panels with overlapping tasks. They do not estimate the probability that a new user will observe a change. The five sequential runs took 966 s. The sorted `sha256sum` manifest for the 542 files under `src/` had SHA-256 `73e0bdd21eeefa02f78164ddd62f4185cf9c3c50d1bcfb82934e438d1cd97d15`. Recompute with `LC_ALL=C find src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum` from the root.

### Check a Discrepancy

Use the [offline requirements](../../../../measurements/README.md#test-data), including the records of the named study for the paired diagnostic. All runs here used HW4, Rust 1.101, and Python 3.15. The elapsed times include local build and checking, with other work on the host. They give a reproduction budget only. A complete five-worker diagnostic took about twelve minutes of wall time across two invocations. An intervening attempt stopped when a file was added during source copying. Its incomplete export was discarded.

```bash
d=crates/bench/compare/compute/width/revisions
python3 -BS "$d/test_rows.py"
python3 -BS scripts/measurements.py repeat siblings
python3 -BS "$d/diagnose.py" siblings --variant sum
python3 -BS "$d/diagnose.py" backups --variant sum
python3 -BS "$d/diagnose.py" barriers --variant both
python3 -BS "$d/diagnose.py" defaults --variant constant
python3 -BS "$d/diagnose.py" recommend --variant constant
```

Use `--variant checkout` to test the working library under the frozen jobs. Its digest can change with later edits. Use `--records DIRECTORY` instead of `--variant` to compare existing unmodified panel files. The paired diagnostic never authorizes a changed record as a replacement for the archive. It does not measure playing strength.

### Other Failures

Both `amortized` and `incumbent` passed their original readers after restoring the measured source. The reruns with changed source bindings agreed on the non-clock fields of 4,296 and 9,072 rows respectively. Replacing a source digest breaks the provenance check even if the readings match. For `barriers`, a single-threaded test run also prefixed the first profile line with the Rust test name. The frozen reader recognized 59 of 60 trials. The [repeat command](../../../../../../scripts/measurement/repeat.py) sets two test threads for this collector, preserving all 60 lines and the original parser.
