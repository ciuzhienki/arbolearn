# One Revision to the Action Scan

The [original plan](protocol.md) permits one correction and one fresh panel. We saw the HW1 results for panel 0 before choosing the correction. The HW4 executable for panel 0 was already built. We had no timings from it at this decision.

On HW1 the geometric mean B/D was 1.0523 across the fixed cases. E/D was 0.9995. The increase stayed below the investigation threshold but affected even deterministic tasks. On `cutoff` the ratio was 1.0888. The optimized AArch64 object for `Mdp::full_scan` calls the mapped iterator's `next` method for each action. It passes a stack address for the intermediate result. This suggests a removable cost. The comparison does not isolate the effect of those instructions from the rest of the build.

## Decision Before Panel 1

Use one local loop over the legal indices for complete greedy scans, including when a certificate leaves a state unresolved. Preserve legal order, the score calculation, checks of losing scores, the lower index on a tie, and the signed zero of the first maximum. Leave the separate runner-up calculation unchanged. Do not tune the compiler or specialize for either processor.

Compare this single revision with the same former library on both hosts, using panel 1 as specified. Retain the initial matrix. Require exact results on both hosts. Prefer the revision if its overall B/D is below 1.02 on both hosts, improves on HW1 by at least 0.03 in the ratio, and introduces no case above 1.20. Investigate an E/D outside the original interval before making a decision. Otherwise keep the initial implementation unless the checks uncover a defect. Use the original decision rules for the split itself.

The two panels differ in seeds and session. Within each panel the former library provides the paired comparison. The difference between panels is descriptive. In particular, a successful revision would support this way of writing the loop with this toolchain. It would not establish a universal cost for iterators.
