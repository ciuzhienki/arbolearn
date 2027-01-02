# Share the Pilot and the Integration Pass

The [first joint implementation](device.md) passed its numerical checks and missed its timing test at both sizes. It computes the old scalar before replacing it. It also scans the pilot twice and prepares the second set of coefficients in one lane. Test a correction to this implementation only.

Use the same data layouts, device settings, controls, comparisons, and gates. Replace the joint kernel with one that computes the shared pilot moments in parallel, caches each paid coefficient once, and accumulates both integrals at the original quadrature points. The reduced polynomial has no higher degree. A known occurrence multiplies the extra product by one and adds nothing to its derivative. The terminal average counts only outside occurrences, including repeats.

Retest the same input edge cases and all 240 served roots for numerical agreement. Use new pages 17 to 20 at 1 and 256 roots. As before, compare the resident joint step with the signed step and allow 50% overhead on at least three of four pages at each size. Freeze the sources before the new GPU comparison. Keep the first observations, including the original miss, regardless of outcome. End the timing study with this version.
