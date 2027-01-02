# Candidate for the paired panels

Keep the checked [integer guide](guide.patch) with the thresholds used in the development comparison. Use the terminal table and a marker for duplicate terminals when n ≥ 16 and K ≥ 2n. Use the reply table for positive final mass, D ≥ 16 and K times the bit length of D greater than 8D. The first rule limits preparation to O(K) extra space. The second bounds worst-case binary search work on smaller jobs. No runtime tuning, model timing or extra input. The combined candidate outperformed either single change on the primary development metric on both CPUs. Neither host tripped the [boundary rule](boundary.md) after the bounds-check revision. No further adjustments.

Run [pair.rs](pair.rs) without development flags, on one logical CPU per machine. Use Rust 1.101.0, edition 2024, search, `-O -Coverflow-checks=yes`, separate rlibs with metadata base and both. Use the same x86-64 host and cross-compile AArch64 with the [previous driver](../reproduce.md). Keep CPU 4 on HW4 and CPU 2 on HW1. Run no other new compute jobs on either CPU during its measurement. Record the first pair separately. The next four pairs use alternating order. Compare the median of their ratios on each seed and case. Each arm repeats the entire block to measure components. Include the complete times and their separate control checks. Use the [registered](plan.md) risk thresholds on median per-seed ratios, counting the 10 μs condition on the production arm. Use [report.py](report.py) and independently recompute the primary ratios from the records.

Input fingerprints in order production Rust inventory, candidate Rust inventory, patch, harness, boundary module and reader

```text
a7a3ea8e0fedf2d5839ece1baae0cf6a30cf8f68013ad555b3832d7548e0aeaf
c3e54d074eba719059c22f58b3a4634a1e0fec31f0e75c35c0d00b1ae4c61221
182258978186180170411e188cc35a4f26b35ae95f2a397be18ff7e94ec4849b
1e63a75983efc54de84325be53a76a1230838a3a210539e88a158a4abd53905d
5e2fcaa2bab7d0ba1ffaa2cfe56dab2f5b03ee3330a66ce2801a4d1fc25b83d7
033accaf6cd2949c4cfc69da8379a190bae310452e0e62bdf041afbb6e6606e0
```

The inventory is the SHA-256 of the SHA-256 listing of all Rust source files under `src`, sorted by relative path in byte order. Use the [build](build.py) to reproduce both inventories. A later change to tests can be kept out of measured builds.
