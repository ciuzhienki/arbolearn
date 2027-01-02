# Independent confirmation of the revised cost test

Freeze this design before building or seeing timings of the revised solver. Reuse the [first blind protocol](../protocol.md) for the definitions of radio, route, margin, solver arms, numerical checks and scope. The radio and route gains and the slowdown on margin motivated this revision. Keep their original measurements separate.

The automatic method stays dense if the number of legal actions with more than one outcome is at most the state count n. D counts legal single-outcome actions. L adds the lengths of local successor intervals in state order, ignoring empty intervals and counting equal consecutive intervals once. Two successive opportunities must omit at least n + L + 2D actions to keep screening. Since at most 2D deterministic actions can be omitted, at least n + L omitted actions must be stochastic. When the global upper increment equals the floor, every local maximum also equals it. No local scan is then needed. These are counts of logical operations and say nothing about their elapsed time.

## Additional cases

### Locate a hidden item

A sensor locates one of sixteen equiprobable positions. State (i,j) represents the interval from i inclusive to j exclusive. List states in increasing i, then increasing j, with 0 ≤ i < j ≤ 16. Begin in (0,16). A singleton is terminal. Action k−1 queries cut k, with k from 1 through 15 and i < k < j. A query may fail to reveal a side. In state and legal action order use the next SplitMix64 word to set its cost to (8 + word mod 16)/16. Subtract the cost on every outcome. Store a self transition with probability 1−(j−i)/16, then the left interval with probability (k−i)/16 and the right with probability (j−k)/16. Omit zero probabilities. Use γ = 1, tolerance 2⁻²⁷ and limit 256. The start index is 15. This is a simulated inspection problem.

Let H(i,j) be the minimum expected cost multiplied by j−i. It vanishes for a singleton. Waiting for a conclusive signal gives the integer recurrence H(i,j) = min over cuts of 16 times the query cost plus H(i,k) + H(k,j). Require an optimal cut, convergence and absolute error at most 2⁻²⁰ everywhere. Require positive zero and no action on singletons. Even a sequence of one-position reductions needs at most the sum of 16/m for m from 2 through 16 in expectation. This sum is below 39.

### Nearly all decisions have three choices

Use 96 states and eight slots, γ = 1, tolerance zero and limit 128. First draw a parity bit. States with odd index plus parity are called odd here. Every state has three legal actions, except the first odd state which has four. The remaining slots are empty. In state order, draw a gap from 1 through 7 eighths, a penalty from 1024 through 2047, then one probability from 1 through 7 eighths per legal action. Use two outcomes in each law, first to state zero with that probability then to state 95 with the complementary probability.

The first two actions both pay −1 with discount one. The third on odd rows pays −1 minus the gap with discount one. Every other legal action pays the negative penalty with discount zero. Both branches of each action have identical reward and discount. The two destinations are distinct. Require value −128, first action zero and residual one after 128 accepted sweeps.

There are 289 stochastic actions, 193 rivals, D = 0 and L = 0. The mixed discounts force an upper increment of zero before the rounding margin. On odd rows the previous third score forces a full scan. On even rows one action can be omitted. Each pair of opportunities therefore saves exactly 96 stochastic actions and remains eligible. It avoids only 96 of 578 outcomes per check, despite the disappearance of all local scans. This is a deliberate challenge to counting omitted actions.

## Schedule and decisions

Draw forty new groups by the earlier SHA-256 procedure using the ASCII suffix `revision/INDEX` and the following public bytes in hex.

```text
506f345682cdf1b9c7ca08b981d5d3cbe79699855cff2d15b2b8427d616ce9f7
```

Use the lexicographic permutation at seed modulo 120 of the ordered list radio, route, margin, locate, three. Restart SplitMix64 from the group seed for each family. Use a single pinned CPU and at most 120 wall seconds per host excluding compilation. Run 200 cases per host. Warm each arm once. Record nine order pairs per case. For zero-based pair j take rotation (group + j) modulo five of the earlier five orders, followed by its reverse. Include every bitwise check and destructor inside the corresponding interval. Preserve all 90 elapsed durations on each row. Under the earlier execution-failure rule one complete rerun may repair an identified fault. No timing-based repeats or exclusions.

For each order pair add its two intervals per arm and form all four ratios as before. Use the median of nine ratios for that group and contrast. Use ranks 10 and 31 of forty group ratios. With two hosts, five families and four contrasts, the two-sided binomial union bound under independent stable groups is below 0.0272. Repeated measurements do not create extra independent groups. Serial dependence can weaken this bound. Report the previous diagnostics, plus the count and worst ratio of all single order pairs and individual orders at or above 1.10. Retain both types of slow event even if the group median passes.

Require all cross-host deterministic checks. Require upper endpoints at most 1.10 against both full scans in every family on both hosts, and fewer than ten of 200 group ratios at or above 1.10 against previous production per host. Require at least one common application among radio, route and locate meeting all the earlier speed and duplicate criteria on both hosts. Report the unseen application separately. The synthetic challenges cannot establish application gains. A failure leaves explicit selection available.
