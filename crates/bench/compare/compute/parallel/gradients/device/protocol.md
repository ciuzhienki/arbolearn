# Parallel Signed Targets

## Fixed Question

Can parallel reduction inside each of four ticket lists lower the latency of a resident gradient step? Keep the [paid actions](../../drawset/draw.py), their scores, the four complete lists, and all legal prior masses fixed. Use no further queries. Check the scalar backup and every component of the signed target before feeding the result to a student. The earlier [two-state solver](../../bitwise/README.md) implements another recurrence.

Use the full permutation integral of the other tickets in each list, including repeats. For length L use `ceil(L/2)` points of Gauss--Legendre quadrature. Each excluded product has degree at most L − 1. This is exact in real arithmetic. The floating implementations need only agree to absolute error 1e-11 per coordinate, scalar, target mass, and updated parameter. For any list longer than 64 move the entire root to the independent host evaluator with no length cutoff. Retain every draw. Check a forced overflow in a mixed batch. Report fallback counts. Keep requests with fallback out of the resident speed decision and show their actual device widths separately.

## Three Schedules

- **Row** has one thread per root. It computes the four fits, corrections, and dense output in sequence.
- **Fold** has one thread per list and a parallel dense output. This controls for the simple gain from independent fits and a parallel write.
- **Warp** has one warp per list and the same dense output. Distribute the observations and quadrature nodes within each warp.

All three use the same prepared, root-major layout. Count layout formation separately. Keep input coordinates for unknown scores poisoned. Compare native C++ on one host thread with the same operation and a separate Python evaluation of the original equations. Validate short integrals by enumeration. Simulate the device code on a CPU before using hardware. Test duplicate actions, shared actions, the range endpoints, a negative coordinate, and variable widths. The optional 48 first validation packets from a fixed Go network serve only as additional agreement checks. Do not use blind games or timing on those packets.

Measure two resident operations. The first writes the complete signed target and scalar. The second also launches a common consumer. It updates logits by `(target − softmax(logits)) / 16` and moves the student scalar one sixteenth toward the backup. Start each request with unchanged logits in [−1, 1]. Never draw actions from the signed target or clip its entries. Measure a third path with both transfers around the second operation. The quadrature table remains resident. Report transfer cost separately. No timer here includes game transitions, policy inference, plan generation, estimation of model scores, network differentiation, or optimizer state.

## Collection and Decision

Use six independent synthetic pages indexed from zero with 256 roots of width 362. Also measure each first root alone. Seed Python `Random` for each page with `673201 + page`. Cycle through constant, diffuse, and concentrated positive integer priors by row. Generate bounded scores only at queried indices. Use the [ticket plan](../../drawset/draw.py) with multipliers from 6171993 to 45605201. Lock the source inventory and run offline checks before hardware collection. These are public engineering inputs. Keep any failed attempt separate and identify a fix before repeating.

Alternate batch order by page. Visit all six permutations of the three schedules. For each schedule rotate the three paths by permutation index. Use the [existing timers](../../blocks/kernel/samples.py) with a warm call, five individual calls with a final synchronization each and one group of three calls. Compare all output digests after warm, individual and grouped calls, and across schedules compare numerical results to the host oracle. Poison outputs between sets. Report medians of individual calls separately from device events and synchronized grouped time. Record setup, transfers, buffers, clock samples, and the host configuration. Exclude setup, validation, and telemetry analysis from operation time.

For each page and batch size take the median over six orders of the ratio of Warp time to the faster of Row and Fold for that order. Use the median of five individual synchronized calls per schedule. Require a ratio at most 0.8 on at least five of the six pages for the resident student step. Evaluate each batch size separately. Report the ratios for the target and transfer paths too. Include the host baseline. The rule screens for further engineering on one device. It establishes neither a population speedup nor an improvement in play, training quality, or full model cost.
