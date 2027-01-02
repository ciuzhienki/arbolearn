# Decision Screens for Storage

## Practical Effect

Apply these checks to each [contrast](protocol.md) and separately against direct feedback. The latter is a guard on spending any search budget. Within a fixed width and layout, average both shock rates per block. Require the mean gain to reach both 0.5 cost units and 5% of mean control regret. Also require no mean loss at either rate. Require no loss in the mean across rates against Independent and T16.

A block is severe if **either rate** incurs a paired loss of at least 32. Count blocks with a paired gain of at least 32 separately, including mixed blocks. Subtract this second count from the first for the net count. Cap the first count at one block in development and 64 in validation. Cap the net count at one and 16 respectively. Count blocks with a loss above 256 at either rate. Cap their weighted fraction at 1/1,024. Report gross loss amounts and worst cases. At each rate allow at most 0.005 increase in mean shortfall probability and 0.25 increase in mean tail deficit. These practical screens use point estimates. Passing provides no safety guarantee.

## Independent Repetitions

In development use 32 equally weighted independent blocks. For validation take M = 2,048 initial states with equal weight. One block includes one draw of the tie order, planner inputs, and hidden permutations, paired across rates. Repeat state i a fixed Rᵢ times. Within each state give each block weight 1/Rᵢ, including in the safety counts. The sum of block weights is M, so 64 weighted loss blocks mean a fraction of 64/2,048. The raw loss counts and amounts, spike exposure, and work tables count every invocation without these weights. The worst single loss includes every repetition.

Compute the exact range of all eight expected action costs under fixed feedback at each state and rate. Average the two ranges per state to obtain Bᵢ. Before opening development set Rᵢ to the larger of one and the ceiling of Bᵢ/127. The [allocation](oracle.py) uses no sampled decisions. It gives 1 to 14 repetitions and N = 8,473 independent blocks per opened cell. Charge all N at both rates and the same number of rollouts per method. The external scheduler alone uses the counts. Each planner starts anew without access to counts, the block index, or scoring labels.

Derive separate planner, layout, and tie keys by hashing the panel salt, unique block index, and stream name. The index advances on every repetition. The reader checks for repeated planner or layout keys. The probability argument models these generated streams as independent across blocks, conditional on development choices. Coupling across methods, rates, and cells within a block is allowed.

## Simultaneous Bounds

Let Xᵢⱼ be paired gain averaged over the two rates for repetition j at state i. The target μ is expected gain averaged uniformly across states. Put Yᵢⱼ = Xᵢⱼ/Rᵢ so |Yᵢⱼ| ≤ 127 and the sum of their expectations is Mμ. Take c = 128 in cost units. Independence and the arithmetic-geometric mean inequality give

`E[∏(c + Yᵢⱼ)] = ∏(c + E[Yᵢⱼ]) ≤ (c + Mμ/N)ᴺ.`

All factors are positive. By Markov's inequality, `(N/M) ((∏(c + Yᵢⱼ)/480)^(1/N) − c)` is a lower confidence bound with tail probability at most 1/480. Negate the bound for −Y to get the upper endpoint. Cover all 12 individual contrasts simultaneously by the union bound. Four primary slots and eight secondary slots have two tails each, so the total error is at most 24/480. Keep this divisor even for duplicate or unopened slots. The joint secondary claim requires both individual results. There is no inference about new tasks.

Use exact integers to compare `∏(c + Yᵢⱼ)` to `480 cᴺ` after clearing the common denominator. Report endpoints using logarithms. The observed mean must exceed `(N/M) c (480^(1/N) − 1) ≈ 0.3860`. A constant gain X of 0.3863 suffices for this interval alone. One draw per state at the global range ceiling of 1,687 with c of 1,688 would require more than 5.096. Dispersion can still hide useful small gains. Report quantiles and spread across state means in validation.

For comparison, consider independent gains of 1 with probability 0.99 and −200 otherwise. The true average is −1.01. A sample of 128 can miss every loss with probability `0.99^128 ≈ 0.276`. A conventional interval based on sample variance then collapses to 1. With `c = 201` and 128 observations, the product bound cannot certify even 128 gains of 1. This is a check of the interval, independent of the practical screens.
