# Preparing the Halving Comparison

## Source Identities

Use a private build directory under `archives/lab/`. Follow the [build instructions](build.md) to prepare two independent device libraries from each source. Verify [the image function](../tracking/build.py) on the restored source and its private copy. Apply [the patch](prefix.patch) once in that copy with no offset or fuzzy matching. Only [the halving module](../../../../../device/src/kernel/halving.rs) changes. No edit to a shared source or dependency cache is necessary.

| Input | SHA-256 |
| --- | --- |
| Original device image | `d012524a079c976861a094b12aba8e4c5c1739371e2861ae8b1b34d814b69493` |
| Candidate device image | `7fab9d9ae8bbf9b5d1d3ed8481538b19913ffee44fb67a08bc938e78b45e3150` |
| Patch file | `a8727295a5ea930e38c448096475c72045003ac4c7fb3e0911540505aac667e9` |

## Required Search Invariants

Check the following conditions before porting the patch or changing the scheduler.

1. **Every candidate slot is valid.** The [fixed planner](../../../../../device/src/plan/start.rs), its [cached ordering](../../../../../device/src/table/order.rs), and the [live planner](../../../../../device/src/kernel/model/round/live.rs) select distinct positive priors. A decision with legal moves and no remaining mass gets uniform weights. The weights `[0, 0.5, 0.5]` give two candidates. The [first visit](../../../../../device/src/kernel/steps.rs) already reads the list that `begin` copies in full, even at maximum width. That list can be any permutation. A shortcut that returns an index directly for a whole menu cannot identify a suffix after a swap.
2. **A visit completes before the next choice on its root.** The first pass either exhausts the budget or establishes positive counts and child links. A backup increments one root action once. A [pending callback](../../../../../device/src/kernel/model/round.rs) resumes the selected edge with the original buffers. The [group driver](../../../../../device/src/kernel/model/group.rs) saves the path across a projection. The [warp driver](../../../../../device/src/kernel/model/warp.rs) delegates root selection to one lane. Rows use separate indices. An arbitrary resume position with an unrelated list would violate the contract.
3. **Cuts follow whole rounds.** The [fixed schedule](../../../../../device/src/plan.rs) and the live schedule spend multiples of the old width. A remainder forms a narrower round. At a round boundary all survivors have count `c`. After `j` choices, the first `j` have count `c+1`, the rest `c`. The first entry supplies the maximum and only the suffix has minimum count. At an immediate cut the old ranking still selects all survivors. For a new width above two, move the selected winner to the front before continuing. At width two or less the old code applies. The depth-one shortcut completes the budget without further individual decisions.
4. **Ranking reads the current scale.** [Policy improvement](../../../../../device/src/kernel/policy.rs) for a standardized cut uses minimum and maximum counts, with no probability sum or value completion. A changed scan order preserves these extrema. The [backup](../../../../../device/src/kernel/backup.rs) updates the scale when a new observation arrives. The patch reads it again, uses the same fused score and exact comparison on rounded ties, then breaks remaining ties by prior and original slot. Moving a candidate never changes its slot. A failed row stops before ranking again. Final improvement visits the whole menu in natural order and writes the report before any caller reads it.

The patch adds one test for three failure modes. The [double](../../../../../device/src/kernel.rs) and [single](../../../../../device/src/kernel/single.rs) modules each compile that test. With width four and slot three best, a swap can leave `[3, 1, 2, 0]`. A tie among the remainder must choose zero. At width eight and budget eleven the cut has already chosen seven, leaving zero and one. At width three a fresh residual reverses a pair. Reusing the earlier scale gives the wrong second choice.

## Static Table Execution

Every timing case uses the same [table launcher](../../../../../device/src/cuda.rs). Each root has a positive budget and several legal actions. Both builds call the double precision [search kernel](../../../../../device/src/kernel/steps.rs) with one thread per root and blocks of 64. Batches of 1, 64, and 1,024 request 1, 1, and 16 blocks. Only one thread searches in the smallest case. The recurrent group and warp paths are outside these measurements. The [action kernel](../../../../../device/src/cuda/targets/search/actions.rs) checks all results in blocks of 128 and returns one 32-bit word per root. Host time includes waiting for the words and decoding them. These launch settings come from the source. No instrumented counter or trace separates kernel stages.

## Timing Checklist

- Verify the four crossed roles and all executable fingerprints. Keep private compiler response files and paths outside the record. Use new panel keys only after registering the [protocol](protocol.md).
- Run [the probe](probe.rs) with `--check` for a CPU check without a CUDA launch. The same source builds without a device toolchain given two CPU libraries. The commands below use the CPU response file from the matching pair and write only to the private directory.
- Run the registered probe without arguments for both mixed pairs before collecting clocks. It checks the CPU once per library and calls `run_columns`, `run_actions`, and `run_columns` again on the same prepared CUDA table. The prepared object fixes its roots. For width 32 and caps four and two, also prepare independent batches of one and 64 rows on the same uploaded table between full reports. Compare each reordered row with its original through all six fields, including masked and sparse inputs. Repeat this comparison on the CPU. Keep the full output, including field counts for any differences between backends.
- Require 308 configurations, 6,468 roots, and 408,660 field entries per main report comparison. Each library also checks 260 reordered roots and 34,580 entries per backend. Across both mixed pairs the probes run 26,912 CPU roots and 78,656 CUDA roots. The probe uses 11 widths from two through 33, two precisions, 14 search or table variants, and 21 rows with mixed budgets per batch. It covers a full list in prior order, holes, zero weights, masks, terminal and chance roots, partial rounds, noise, and fallback rules.
- Keep the paired records and a verified backup outside Git. Check digests and report any missing item before publishing a summary. The probe tests public table outputs. It cannot establish equivalence of all internal traces, recurrent kernels, or device handling of every extreme floating-point input.

```sh
p=crates/bench/compare/compute/parallel/prefix
rustc --edition=2024 -O -Dwarnings @"$cpu_pair" "$p/probe.rs" -o "$w/check"
"$w/check" --check
```

To run the focused test without a GPU, set `copy` to a private source image after applying the patch and `core` to the matching CPU library for `arbolearn`. Expect one passing test under each of `kernel::halving` and `kernel::single::halving`.

```sh
rustc --edition=2024 --test --crate-name=arbolearn_device \
  --cfg 'feature="vector-tanh"' --extern arbolearn="$core" \
  "$copy/crates/device/src/lib.rs" -o "$w/unit"
"$w/unit" --test-threads=1 rounds_keep_the_slot
```
