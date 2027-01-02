# Parallel Backups Inside One Tree

## Development Question

The [row experiment](../spread/README.md) leaves each reverse pass serial within one tree. Start with its fixed task generator and its opened validation inputs. Do not reuse its test keys. Measure dependency counts before timing any alternative. This is a feasibility check on existing tasks. No change to search, the backup rules, or their precision is under test.

For an expanded row, enumerate the allocated nodes in increasing logical order with `node_at`. This order may differ from arrival order. Exclude the root. Feasible waves process a contiguous suffix, at most 32 nodes at a time. Count the widest feasible suffix with independent policy storage and also when only one node can write a policy. Compare with the longest chain, serial processing, and widths 4 and 8. Include unbalanced roots and both precisions. The mean per row alone can hide a long critical path, so also sum the maximum counts within each request.

Do not infer time ratios from the number of waves. For a candidate to justify a device pilot, require at least a twofold reduction in the maximum number of rounds in two of the four main shapes. Keep a second check for cases where the batch is already wide enough to fill the device. Time task generation, startup, and synchronization separately in any follow-up.

## Correctness Conditions

Let the physical identifiers in the next window be strictly increasing in logical order. Every parent has a smaller identifier than its child. For the current window set `M` to its largest parent identifier. Process just the nodes whose identifiers exceed `M`. Each child they need is already complete. Extending the suffix past this boundary would include the parent with identifier `M` if that parent belongs to the window. At least one node is eligible. Repeating this choice minimizes the number of contiguous waves for the given width. Any shorter first choice leaves a larger prefix, and deleting completed nodes from later waves cannot introduce a dependency.

A proof about tree edges does not suffice for a device launch. Concurrent policy computations must own disjoint temporary weights and preserve all stored priors for later passes. Retain the serial action order and player order, dependency barriers, depth horizon, error precedence, and root readout. Any difference in returned words or reported failures blocks promotion. Test recovery by reading the same tree again.
