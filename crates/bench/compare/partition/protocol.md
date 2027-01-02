# Checking the Crate Split

The pre-split default already uses the permanent winner certificate. This study tests whether moving the finite solver, shared reductions, and sampling code across crate boundaries changes its outputs or the wall time of a complete solve. It revisits established workloads. New seeds do not create new tasks.

## Design

Compare one optimized executable per host, built with the installed Rust compiler, edition 2024, optimization level three, no target-specific CPU flags, and the learning and RL features. Use one logical CPU on HW1 and one on HW4. Compile each version independently. Keep the pre-split source inventory, generators, order rotations, stopping rules, and reference checks of the [permanent certificate study](../compute/width/screening/permanent/README.md). These are warm solves on existing tables, including startup from zero, inspection, allocations, final readout, and drop. Exclude model creation, compiler startup, process startup, and record formatting. Record build time separately. There is no experiment on peak allocator usage.

Use five arms. In each of five rotations execute the indicated order and its reverse. Arm `a` is the current full scan, `b` the current default, `c` the current one-step screen, and `d` and `e` identical calls to the pre-split default. Shuffle the 24 cases independently for each seed. Check every table entry and every bit of all returned values, residuals, action indices, and sweep counts before timing. Also run the original differential suite with the pre-split default as the reference. Abort on any discrepancy. No timing outlier is dropped.

Derive a seed from the first eight SHA-256 bytes of `arbolearn/partition/0/i` as an unsigned big-endian integer, with decimal `i` from 0 through 15. Use the same schedules on both hosts. A correction can use panel 0 for diagnosis. If it changes an execution path, repeat once with panel 1 in place of 0. Report both. A machine failure permits a complete restart of that host. Keep failed attempts separate.

## Decision

For a case within a seed take each arm's median nanoseconds per solve. Compare `b/d` and use `e/d` to assess timing noise. Average log ratios equally across the 24 fixed cases per seed, then across seeds. Report the geometric mean and a two-sided percentile interval from 20,000 bootstrap draws of 16 whole seeds. Use Python's `random.Random(45701)`. The interval describes variation over seeds within this run. It excludes host, session, and build variation.

A geometric mean above 1.10 on either host or any case above 1.20 triggers investigation. Also investigate either control mean outside [0.95, 1.05] before attributing changes. Report the full case matrix and the worst case regardless of direction. Use thresholds as engineering diagnostics. There is no family of case-level significance claims and no change to algorithm defaults based on these timings. A correct split can still be useful for independent consumers. Distinguish that decision from speed recommendations.
