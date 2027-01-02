# Sharing One Dispatch Model across Four Decision Rules

## Question

Can four requested policies reuse action scores fast enough to beat four separate calls on the same [packed graph](../factor/packed.md)? Test the original prior, maximum, forward KL, and reverse KL on one CPU thread. Policies share observations and can produce different successor values. A client asking for one policy pays for just that rule. We compare costs for fixed outputs.

## Fixed Cases

[Dispatch](model.rs) uses a directed 32 by 32 street grid. A revision fixes positive edge costs. Compute shortest routes from each hub once, stopping when all hub distances are final. Reuse the matrix across periods and policies. Targeting a hub yields one of K destinations starting there in circular order with weights K through 1. Enumerate every destination. Subtract travel cost from a fee set by period, destination, and revision, then divide by 128. Discount by 0.97. At the horizon subtract the cost of returning to hub zero in the same units. Priors are proportional to the reciprocal of one plus distance to the target. Use penalty 0.25 and zero interior prediction weight.

| Case | Roots | Hubs | Periods | K | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| local | 1 | 12 | 5 | 1 | Small request with several decision layers |
| fleet | 64 | 64 | 3 | 8 | Many roots with broad chance branches |
| last | 64 | 64 | 1 | 8 | All scores can be shared |
| depot | 64 | 64 | 2 | 8 | Mandatory final return from every hub |
| mixed | 64 | 64 | 2 | 8 | Mandatory final return from hubs 0 through 31 |

Mandatory returns go to hub zero without fees or diversions. Otherwise every hub is a possible target. Each graph contains all roots. The final three cases deliberately favor sharing.

## Arms

The [driver](main.rs) uses the original `solve_into` for four individual requests and for **serial**, the strongest separate-call baseline here. Serial shares one graph and retains independent outputs. Each [joint traversal](joint.rs) writes five result vectors separately per rule.

- **plain** interleaves rules at each state without sharing scores.
- **static** computes scores once if all later levels have at most one action per state. Leaves agree across rules. A forced move has mass one and gives equal values if successors agree. This induction covers the first branching level encountered in reverse. Track it with one flag.
- **equal** also shares outside this suffix if every successor value used by an action matches bit for bit across rules. Check in outcome order until a mismatch. Charge these checks. Distinguish signed zeros. For scores 0 and 1 a uniform prior gives value 0.5 while maximum gives 1 despite identical best actions.

In mixed, first-period targets 0 through 24 send all eight outcomes to forced moves. Equal can share at least `64 × 25 × 8` additional outcomes. A finer static mask could also exploit this structure. In local and fleet, positive prior mass on all actions makes exact agreement between maximum and prior unlikely outside the suffix.

Use the original score and improvement functions. Preserve outcome order. Any rule error fails the joint request. A discrepancy in any result bit or action index against serial invalidates the run. Check outside timers. Count shared actions, shared outcomes, and successor tuples probed separately.

Sharing J of E outcomes removes 3J of 4E outcome evaluations. This implementation keeps all policy updates and writes. At unit cost per outcome and fixed other work P, the ideal ratio is `(4E + P) / (4E − 3J + P)`. At P zero the static ceilings are about 1.23 for local, 1.33 for fleet and mixed, and 4 for last and depot. Timing also reflects locality, code generation, and unequal costs.

## Service Boundaries

- **warm** starts with one validated graph and reusable buffers. Poison buffers, solve, and check full replacement before timing.
- **table** starts with supplied hub distances. Charge row generation, packing, validation, output allocation, and solves.
- **street** starts with street costs. Also charge one shortest-route computation per hub.

Both construction cases add diagnostic **repack**. Four handlers share all rows but pack one graph each, discarding one graph before packing the next. Exclude this arm from speed claims. All timed paths exclude parsing, repeated model generation per policy, and startup. Include intermediate buffer release. Stop before inspecting or releasing outputs. Sample distance preparation, row generation, and packing once separately at block start. Those colder timings cannot decompose later requests.

## Schedule and Decision

Use one Rust executable (`rustc --edition=2024 -O -Ccodegen-units=1 -Cstrip=symbols`). The [launcher](run.py) checks affinity to one logical CPU. Frequency and neighboring threads remain uncontrolled. Reserve revision 24 for development. The pilot preceded mixed and the revised evaluator. Run revisions 0 through 23 once in one process. Retain incomplete attempts and document failures. Accept the first complete batch. Allow no exclusions or replacements.

Use identical inputs across arms. Rotate cases 0, 1, 3, 2 by revision modulo four. Insert mixed at revision modulo five. Cycle service boundaries from revision plus case modulo three. Index four singles in rule order followed by serial, plain, static, and equal. Use order 0, 1, 7, 2, 6, 3, 5, 4 shifted by revision, three times the case, and five times the boundary, modulo eight. Insert repack at that shift modulo nine in construction cases. Its positions are only approximately balanced. Output checks between requests may warm caches.

Use monotonic nanoseconds. Average eight readings per local warm and table block. Other blocks take one reading. Report median and nearest-rank 90th percentile across 24 blocks per arm.

Within each of 15 settings compare serial/static, plain/static, serial/equal, and static/equal. Report median paired ratio and order statistics 4 and 21. Under independent continuous draws with a common median, the two tails cost `2 × sum(comb(24,i), i=0..3) / 2²⁴` per comparison. Across 60 comparisons this spends less than 0.05 by the union bound. Road costs overlap across revisions and neighboring timings can be dependent. Treat intervals as descriptive on this machine.

Require observed median at least 1.05 and lower endpoint above one against both controls for each candidate. Equal must also share at least one extra outcome over static in some block. This screens for follow-up without certifying a population gain of 5%. The comparison with plain controls traversal order.

## Memory

After timing, collect Linux process peak resident memory in fresh invocations on revisions zero through four. For each construction case, run reverse alone, serial, static, equal, and repack, rotating left by revision. Supply one distance input per table group. Report each arm's median separately. Startup, the allocator, and staging contribute to these coarse readings.

For S states, A actions, E outcomes, and B level boundaries, count eight-byte words. Input rows use `B + 4S + 2A + 4E`, the packed graph uses `B + 2 + 4S + 3A + 4E`, and each output uses `3S + 2A`. These sizes omit spare capacity, metadata, distances, and routing scratch. Joint requests retain four outputs.
