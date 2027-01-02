# Recovery with a Single Hidden Input

The [guarded run](../guarded/README.md) completed without needing its fallback on any measured fit. This diagnostic deliberately selects Inventory replays that force a one-row table. It uses new inputs and no previous training records. It makes no timing comparison, incidence estimate, or claim about deployment.

## Input Selection

Start at seed 4200100000000. Examine consecutive seeds in ascending order. Keep Mix cases with a first batch of four, a two-update probe that selects 32 updates, and more than one feature over that first block. Stop at the eighth case whose last update in this block contains just one distinct current or successor feature in total. Keep these eight cases and the first eight eligible cases with exactly two such features as controls. The [screen](screen.py) uses only the replay generator. We inspected the counts and feature sets before freezing [the seeds](seeds.sha256). No trained outcome entered selection. The [builder](build.py) checks the commitment, copies `seeds.txt` into the private module as `single.txt`, and inherits the [table builder](../window/build.py) that adds a starting position to each index. The full reviewer checks the first qualifying cases and verifies uniqueness of all 13 feature vectors for each selected seed. The root question concerns the first cut after update 31. We do not test the later cuts or reuse the failed trial.

## Single Update

Train the ordinary Inventory cursor for 31 updates with the registered [settings](../window/protocol.md), including target synchronization after 28 updates. Keep the same weights, moments, target, inputs, actions, and row order. Compare the next update with no restart to five branches from an identical in-memory checkpoint.

- **Restart** restores the ordinary cursor.
- **Suffix** builds the remaining one-update projection table.
- **Guard** builds the same table and falls back to ordinary training when its count is one.
- **Pad** appends a copy of the sole feature in a one-row table without referencing the extra row. For larger tables leave it unchanged.
- **Whole** builds the original 32-update span again and looks up only update 32.

For every branch compare the loss bits, predictions, targets, gradient, both Adam moments, model weights, final training and exported state, and greedy choices on both networks. Keep the digest of the common starting state, the packed replay, and each resulting state. Count changes relative to the uninterrupted cursor within each processor. The reviewer compares the recorded unsigned loss bits, digest strings, and greedy action lists. The Rust code counts component differences while the arrays remain in memory. The tests use a separate seed 1233820. A matching digest cannot prove equality of unrecorded operations. If the two common states differ across processors, report the difference before interpreting the update.

## Projection Control

Immediately before the update take the first current input and repeat its exact feature bits in groups of 1, 2, 4, 9, 10, 12, and 13. Keep the tested input at row zero. Use the same matrix operation on the online and frozen weights. Compare the 127 raw coordinates before bias and the activations after bias and ReLU with the four-row calculation. Select the first coordinate at which scalar fused and separately rounded reductions differ, if there is one. Check the recorded operands independently using rational arithmetic with binary32 rounding. A matrix kernel can reorder its reduction. Report any result matching neither calculation.

We expect the one-row case to change activations and sometimes the update on Arm. The controls test whether the same effect appears without a single row. Only the repeated input control isolates the row count while fixing row zero. Whole can change both the count and row position. Pad changes from one to two rows for minimal additional projection work. Record every case even when the loss or greedy action remains unchanged. Report all mismatches in the proposed remedies. Exact equality on these cases cannot establish that a particular historical failure arose at this step, or that every other kernel, input, grouping, or architecture will agree. The [source list](source.sha256) fixes this diagnostic before running the model. Use one execution on each processor. Preserve failures and do not replace cases.
