# Recursive Search with Credit Intervals

This [Rust worker](main.rs) implements an approximation to [recursive Monte Carlo tree search](../../../../../../docs/design/details/recursive-search.md). It separates the distribution of work from the improvement of the policy. It also runs the [fixed controls](../../width/defaults/method.rs) and [alternative backups](../../width/redraw/README.md) on the same transition table. Only the recursive rule uses the interval representation.

## Layout and Dependencies

With `B` transitions, give the root `B+1` credits. Each node consumes one credit for its own prediction. Split its remaining `k−1` credits over the actions by systematic sampling from positive integer weights. Only children with positive counts appear. A subtree of size `k` starting at slot `s` occupies `[s,s+k)`. The first child starts at `s+1` and each later child starts immediately after the preceding child's interval.

Induction gives a unique writer for every slot below the root, a strictly increasing address on every path, and exactly `B` edges, even if several edges lead to the same state. After generation, child counts let a reader walk siblings without pointers. On a CPU one forward and one reverse scan suffice. [GPU schedules](../waves/README.md) can instead process each depth together. This still stores an implicit tree. Removing the order or merging equal states can change the backup when the corresponding budgets or descendants differ.

The [arrays](layout.rs) hold credit count, state, incoming edge, and two alternating depth tags in five integer planes, plus propagated value and residual in two real planes. Each root has a policy row. Value storage is in player zero's units. Player one uses the opposite sign to improve its own decision. After improvement, convert back before passing the result up. A parent receives its child's mixed value plus the immediate reward once. There is no chance node, hidden state inference, or variable discount in this worker. Absorbing loops spend budget.

## What Is Approximate?

For the sampled children, let `p` be the prior renormalized on this support. At a node with more than one credit set `λ = C / sqrt(k−1)` and `g_i = (max Q − Q_i) / λ` in the actor's units. The posterior masses are `p_i / (d+g_i)` where `F(d) = sum_i p_i / (d+g_i) = 1`. The expected child value has `k−1` votes and the initial prediction retains one. The root picks the first maximum posterior probability. See the [readout analysis](../readout/README.md) for a comparison with maximizing the estimated Q directly.

[Newton's method](kernel.rs) starts at the total prior mass on the best actions. The solution `r` lies between that mass and one. Convexity keeps exact iterates below `r`. For an iterate `d`, the Newton increment is `(r−d)` times a weighted mean of `(d+g_i)/(r+g_i)` with weights proportional to `p_i/(d+g_i)²`. Each ratio is at least `d/r`, so the next relative error is at most the square of the current one. The minimum initial mass is at least `1/(256 × 32767)`. In exact arithmetic 28 updates suffice for a relative error below `1.3 × 10⁻¹⁴`. The implementation stops at a mass tolerance, caps updates at 48, and checks the residual. This exact arithmetic argument cannot bound input rounding or loss of small reward differences.

The offset is a midpoint on a 16-bit grid determined by the root key and credit address. The boundaries are exact integers on this grid. A sufficiently rare positive action can still be missed for every grid offset. For a continuous uniform offset there is an alternative when all weights are integers. With total weight `W`, cumulative weight `S` and `T` draws, the cumulative count is `ceil(TS/W − u)`. All discontinuities are multiples of `1/W`. The entire vector is constant on every half-open interval `[j/W,(j+1)/W)`. Drawing `j` uniformly from `0..W−1` and using `floor((TS+W−1−j)/W)` therefore reproduces its joint law exactly. This requires an unbiased integer source. A separate offset per cumulative sum would change the joint law.

## Checks and Reproduction

The independent [high precision recursion](oracle.py) builds nested children and solves the scalar equation by bisection. Across 477 generated cases and 95,868 transitions, counts, support, and depths agreed. Excluding four deliberate reward-offset cases, maximum policy error was below `3.50 × 10⁻¹⁵`. Two exact ties picked a later action. With extreme common rewards, cancellation changed one strict choice and the maximum probability error reached 0.1131. The limits matter even when the mass residual is small.

Run the following from the project root with Python 3.11 or newer, Rust, and Clippy. No observations or GPU are required.

```sh
d=crates/bench/compare/compute/parallel/segments
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/segments.XXXXXXXX")
python3 -BS "$d/build.py" --work "$work" --check
python3 -BS "$d/oracle.py" "$work/segments"
```

Each request starts with `id width states budget key methods` followed by one line per state. Specify the actor, a predicted value, and `width` triples of positive integer mass, successor index, and reward. The first state is the root. Specify methods as a comma-separated list such as `K0.25,T16`. Results include the chosen action, budget, prediction count, elapsed nanoseconds, depth, value, root counts, policy, and padding.
