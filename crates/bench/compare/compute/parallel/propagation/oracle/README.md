# Exact Tile Repair

Apply the [boundary argument](../../bitwise/proof.md) to one lane of the [return scan](../../../../../../device/src/returns/kernels.rs). A tile is any deterministic function of its right continuation that produces a left head and all local rows. Verification and replay must implement the same function on the same data. Compare every boundary word by bits, including zero signs and the compensation word.

Number tiles from zero. Let `g[j]` be the old head prediction, `p[j]` the head computed in parallel from `g[j+1]`, and `s[j]` the serial head. Slot n holds the exact terminal state.

```text
D = { j     | g[j+1] differs from s[j+1] }
M = { j > 0 | p[j]   differs from g[j]   }
```

After all parallel writes finish, one worker scans its lane backward. On reaching j the right head is exact. If the input changed, replay j to replace every row, even when the head stays fixed. Otherwise determinism certifies all original rows.

- **Direct** keeps each full parallel head and replays D.
- **Marked** overwrites the first visible row of each tile in M with a NaN. Replay the union of D and M to restore those rows. On an unmarked tile with unchanged input, the old prediction already supplies the full head for j > 0. A genuine nonfinite row can trigger extra work and still needs ordinary validation.

Compare the resulting head with the **old** prediction before overwriting its cache slot. The comparison tells the preceding tile whether its input changed. Induction establishes every visible row and every consumed cache slot. Slot zero has no reader. Its low word would require separate retention or replay if a caller needed it.

## Counterexamples

Use four identity tiles followed by a constant one, terminal zero, and a one-tile prediction from zero. Slots 1 through 4 predict `0 0 0 1`. Only tile 3 gets marked. Repairing it alone leaves tiles 2, 1, and 0 wrong. If tile 2 instead returns a constant zero head, its interior can still change. Direct now replays only tile 2 and Marked replays 3 and 2. Both still inspect the boundaries.

The [test](test_boundaries.py) tags each interior with the exact input it consumed. It checks all binary head maps through four tiles, both terminal states, every prediction, and a second pass with the repaired cache. Four alphabets give 18,720 cases. Numeric equality misses opposite zeros. Rounding a pair also loses the difference between `(1, 0)` and `(1, 2⁻⁵⁴)`. This checks scheduling only. Device arithmetic and synchronization require separate tests.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/propagation/oracle
```
