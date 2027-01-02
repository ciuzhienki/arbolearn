# How few backward slots suffice

Study the coordinate variance constant 4/K on the [given lists](../../../fixed.md). Use real scores and a fixed floor strictly below one. Keep the bound on the number of nonzero entries per realization. Unbiasedness and zero total in expectation remain required. Do not assume a deterministic sign budget, zero total in every realization or a feature guarantee.

## Statements to test

* For **any K ≥ 2** and at each fixed floor, can an arbitrary unbiased estimator achieve 4/K on all finite menus with at most ⌊K/2⌋ entries? Test the obstruction from observing only a single level of a two-level teacher. Verify an explicit finite example at K=4 without trusting floating point logarithms.
* Near a teacher equal to the fixed student in scores, does ⌊K/2⌋+1 suffice to first order? Take the full symmetric cross-list gradient. Given its value, minimize conditional coordinate error with one common budget across signs. Compare its second moment with a simpler compressor that keeps all labels occurring more than once. Include odd K, repeated labels, extreme priors and a case with a single rare perturbation. Look for failure at finite contrast before generalizing the result.

Use direct algebra and exact fractions. Verify the deterministic compression inequality and the two population moments against exhaustive three-label enumeration through K=7. Test integer multiplicity partitions through K=32, both centered and repeated inputs. Include a collision calculation using disjoint positions alone as a deliberately incomplete control. For a finite-contrast screen allow up to 50,000 deterministic or seeded input menus and one correction of any identified defect. Re-evaluate suspected failures with exact probabilities and bounded logarithms. No selection of learning workloads or public interface from these checks. Stop the local claim at any verified failure.
