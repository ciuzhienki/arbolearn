# An independent check of automatic screening

This design was fixed before writing the driver and before observing candidate timings. The two applications model decisions. No parameters came from field measurements. Compare one automatic solver with its dense counterpart and the previous production solver. Keep an explicitly screened control and a second measurement of the new dense solver.

## Cases

Use a single public draw of 32 bytes, encoded below. Hash the decoded bytes followed by the ASCII string `blind/INDEX` with SHA-256. Read the first eight digest bytes as a little-endian integer. Use indices 0 through 39 in order, reject duplicates and reuse the same groups on HW1 and HW4. There is no external custodian.

```text
308072b53a2818c0e8ef94c0e8a594af4d1a6271e6135d2e2f387708840bee05
```

Every case starts at state zero. Traverse the three families in the permutation indexed by the seed modulo six, using lexicographic permutations of the list radio, route, margin. Use SplitMix64 starting from the seed, restarted for each family. All integer ranges below start at zero unless stated. Use 64-bit targets.

### Radio modulation

A link adapts its rate to a fading channel and pays for changing modes. Index 64 states by eight channel grades and eight previous modes in that order. Each step choose one of the eight modes. Spend the first two random words on a power coefficient from 1 through 3 and a switching fee of 1 through 4 units of 1/32, using remainders. For each grade, use the next two words to draw downward and upward probabilities independently from 1 through 3 eighths. Stay with the remaining probability. Clamp at either endpoint. Store three outcomes in down, stay, up order. The next previous mode is the selected mode.

The immediate reward for mode a is a+1 when a is at most the grade, otherwise (a+1)/16. Subtract the power coefficient times (a+1)²/256 and charge the fee if switching. Use γ = 7/8, tolerance 2⁻²⁶ and limit 192.

The grade itself is always the unique optimum. Even allowing the largest power penalty difference, an underpowered mode loses at least 1−45/256 and an excessive mode loses at least 1−3/256−1/2. For fixed grade the previous mode changes the optimal value by at most one fee, since it affects only the immediate charge for a fixed choice. Current and future fee differences together cannot close either gap. Independently solve the eight rational linear equations for a link starting in its matching mode. Deduct one fee whenever the initial mode differs. Require the exact action everywhere, convergence and absolute value errors at most 2⁻²⁰.

### Trips with random delays

Choose among eight travel distances from 1 through 8 on a line of 48 segments. Mask trips past the destination. State 48 is terminal. For each legal departure in state and action order, use one random word. Its low four bits add a toll to 16 + 4d + d² ticks for distance d. Each tick costs 1/64. Bit four selects the delay probability, 1/4 when clear and 1/2 when set. Pay the cost on both outcomes, delay at the current stop first and arrival second. Use γ = 1, tolerance 2⁻²⁸ and limit 192.

A fixed choice until departure costs exactly two or three times the tick count in units of 1/96. Solve backwards with integers, including every minimizing action. Require a minimizing choice, convergence and absolute error at most 2⁻²⁰ at every state. The worst expected number of steps to arrival is at most 96, giving a residual allowance of 96 times 2⁻²⁸ in exact arithmetic. The terminal value must be positive zero and the terminal choice absent.

### A boundary case for the savings test

Use 96 states, six deterministic actions, γ = 1, tolerance zero and limit 128. Draw the initial interval offset modulo 91 and a parity bit. For each state draw a gap from 1 through 7 eighths, an interior penalty from 256 through 511 and a final penalty from 1024 through 2047. At state i action j leads to ((i + offset) mod 91) + j. Actions 0 and 4 each pay −1. Actions 1 through 3 pay −1 minus the gap if i plus the parity bit is odd. Otherwise they pay the negative interior penalty. Action 5 pays the negative final penalty and has discount zero. All other discounts are one.

The exact continuation after t sweeps is −t everywhere. Require action zero, 128 accepted sweeps and residual one. On a 64-bit host the transition payload per state is 384 bytes, exactly eight times the proposed bound. Leaders span five slots. On half the rows an interior loser forces reopening the last slot because the ceiling cannot decrease. On the others one slot is skipped. Two consecutive checks save exactly 96 actions, keeping the cache active while every adjacent six-state interval differs. This challenges the cost test even with constant optimal choices.

## Measurement and decisions

Use one pinned CPU per host with no other scheduled benchmarks. Limit wall time to 120 seconds per host, excluding compilation. Collect process CPU time and peak RSS externally. A driver records elapsed nanoseconds. A diagnosed execution failure permits one complete rerun. Treat a timeout as incomplete and keep every slow observation.

Build identical models in the candidate and previous crates. Verify every legal position and every outcome bit. For each case do an independent synchronous solve using the public action scorer. Check every result against that solve, including the final action indices, binary64 bits of values and residual, and accepted sweep count. Before timing also check invalid inputs, a losing action that overflows, and an earlier signed-zero tie after the switch. Reject any discrepancy. Require every deterministic output to agree across hosts.

A and E denote new dense, B automatic, C explicit screening, D previous production. Warm each once. Rotate the orders ABECD, BCADE, CDBEA, DECAB and EADBC by group index modulo five, then reverse that order. Each interval covers one complete solve, the same bitwise output check and destruction. Exclude model creation, the public oracle, warmups, and text output from these intervals. Include them in process time. Keep all ten intervals and all output bits for each case. Write 120 rows per host.

Sum both orders per arm. Each seed group supplies one ratio per family and contrast. Compare B with the mean of A and E, then B/D, B/C and E/A. Print the median and ranks 10 and 31 of 40. Under stable independent groups the binomial union bound for 24 two-sided intervals is 0.01631. Serial clock effects may invalidate coverage. Report chronological ten-group medians, maximum ratios and counts at or above 1.10.

Require both B/dense and B/D upper endpoints at most 1.10 for every case family and host, with fewer than 5% of all 120 B/D ratios at or above 1.10 on each host. Require one common application with both upper endpoints below 0.90, all ten-group medians below one for both contrasts, and E/A intervals containing one on both hosts. Report every duplicate interval excluding one. The adverse family cannot earn the required win. Failure leaves explicit screening available. These rules supplement the larger registered test.
