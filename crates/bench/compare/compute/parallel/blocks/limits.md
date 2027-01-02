# Four Synthetic Limits

Each example uses one chain and unit discount. A row `(p, a, b, x, y)` specifies the prior on action one, two rewards, and the two probabilities of reaching state one. The price is λ. Both root states have the same action gap. The tests use no forecast instances, labels, or timings.

## Double Rounding Can Reject a More Accurate Table

Take H = 128, c = 2²³, u = 2⁻²⁹ (one unit in the last place at c), terminal (c, c + 2u) and λ = 1/4. Every layer has left and right rewards u/2 and 5u/2 respectively. Both actions in both states have next probability 1/4 and prior 1/2. The exact state difference stays 2u. State zero gains u per layer.

The serial recurrence adds u/2 twice to c. Both ties round down to c.
Execution replay also gets c, so its discrepancy with the serial table
is zero. Both block schedules add the local terms before adding c and
deliver the exact table. The old one-sided comparison failed because the
difference from serial is 128u, about 2.38 × 10⁻⁷, above a 10⁻⁸ allowance
even with an exact candidate. The error belongs to the reference.

## Wire Validity and Scoring Range

Let r = 2²⁴ − 1 and g = λ = 2⁻²⁴. In both states repeat `(3/4, r, r + g, 0, 0)` with zero terminal. The posterior is √(3/4). At the seventeenth backward step, rounding the two action scores before mixing gives a replay value g larger than adding the shift to the base. This exceeds the reference's absolute 10⁻⁸ consistency check.

These first two inputs round-trip through the wire. The current verifier rejects both before scoring because absolute rewards and terminals must be at most 8. It also combines the two certificates for value and gap comparisons. Execution compares replay to the stored reference, so its check uses the candidate execution bound, the reference value bound, and a replay allowance. Quality thresholds remain separate.

For a replay allowance let A = 8(H + 1) and ε = 2⁻⁵². The exact payoffs have magnitude at most A. Given stored child magnitudes at most 2A, subtraction and one fused mixture add at most 7Aε of rounding error. Adding the reward costs at most 3Aε more and leaves both scores within 3A. The second mixture costs at most 10Aε. The two mixtures transmit earlier errors with weight at most one in the maximum norm. Hence the cumulative error is at most 20HAε, below A for the tested horizons. This closes the induction and fits inside the [replay allowance](protocol.md). It does not prove that every input passes the reference's own tighter check.

## Zero Junction Defects Can Hide a Strict Decision

Use H = 128, λ = 1/4 and terminal (0, 1). From time 2 onward pay zero and keep each state. At time 1 the left row stays left for zero and the right row is `(1/4, −1/8, 1/8, e, e)` with e = 2⁻⁶⁰. The right posterior is 1/2. Its exact payoff e is lost by adding e to −1/8 before the shift +1/8. At time zero both rows are `(1/2, 0, 0, 0, 1)`. Both block schedules deliver gap zero instead of e. Their defects vanish and the policy passes, but strict fails.

A wire-only variant uses λ = 2⁻²⁴ and right row `(3/4, −2²², 2⁻²⁶, 2⁻³², 2⁻³²)`. The true root probability is about 0.50097656, while the same rounding pattern returns 0.5.

## Jacobi Moves One Block per Round

For H in {128, 512, 2048} set λ = 1/128, m = H/64 and d = 8 max(m − 7, 0). The terminal is zero. From time 1 the left state stays left for zero. The right row `(1/4, 0, λ, 1, 1)` adds λ/2 to the state difference, while the prior adds λ/4. Both root rows are `(1/2, 0, λ(d − (H − 1)/2), 0, 1)`.

Newton solves these affine suffixes. Six Jacobi rounds leave max(m − 7, 0) junctions with defect −16λ. The root gap moves from +λd to −λd. Executing both policies on the same true continuation gives loss λ(√(1 + d²) − 1). The losses for 512 and 2048 are about 0.05517 and 1.55471, both above H/10000. At 128 one round suffices and the true root is tied. A zero error can still lack a proof of that tie.

## Recheck

Run `python3 -BS test_limits.py` for arithmetic alone. From the same directory, with `blocks` set to the path of the blocks directory, the following commands also exercise the CPU lane simulator and verifier. The simulator checks the equations and indexing on one host thread. Device execution and performance require separate evidence.

```sh
g++ -std=c++17 -ffp-contract=off "$blocks/kernel/block_sim.cpp" -o block_sim
rustc --edition=2024 "$blocks/host/host.rs" -o host
python3 -BS test_limits.py ./block_sim ./host
```
