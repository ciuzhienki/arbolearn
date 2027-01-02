# Sparse Menus in the CPU Planner

## Question and Mechanism

Can [one private change](menu.patch) reduce the cost of an ordinary call to the public [Planner](../../../../../device/src/planner.rs) without affecting any decision, label, or random stream? Use the original CPU library A and its copy B with only that change. Keep default halving, Tracking, standardized scores, and the original budget for every search. Registration covers the [builder](build.py), libraries, programs, panel commitments, and inputs before any timed panel. See the [checklist](prepare.md).

A validates the observation and constructs a list of missing slots whenever its length is below the physical width. A sparse table already marks unavailable slots. B asks whether there is a further legal slot after counting as many as the observation contains. An accepted observation has distinct legal slots. If there is no further slot, these sets are equal and B needs no extra mask. A zero weight, including negative zero, still counts as legal. Both versions reject invalid menus before taking an action.

The extra scan can cost time for a true subset. Removing a redundant mask can also enable existing shortcuts. The [initial plan](../../../../../device/src/plan.rs) can reuse the ranked priors of a state. The [CPU driver](../../../../../device/src/plan/host.rs) can [solve a repeated decision once](../../../../../device/src/plan/repeated.rs) and gather its results. A fast repeated case alone gives weak evidence about the cost of processing an individual menu.

The [observation check](../../../../../../src/rl/control.rs) rejects duplicates before the slot membership check. Without this premise, a list such as `[0, 0, 1]` could match the size of `{0, 1, 2}` and incorrectly release action two. The [initial shortlist](../../../../../device/src/plan/start.rs) compares the original weights in a deterministic row, just like the [ranking index](../../../../../device/src/table/order.rs). Only noisy rankings use a logarithm. Noise disables that index. All-zero inputs become uniform over legal actions when [packing the table](../../../../../device/src/table/pack.rs).

## Paired Inputs

Use eight independent 256-bit keys. Register SHA-256 of each raw key. Use the `menus/` digest domain in [cases.py](cases.py) for the seed, case order, timing order, and first process. Both orders use the same inputs. Both budgets share tables and lane streams. Use one CPU thread. No accelerator, inference service, or training data is involved.

The [generator](inputs.rs) builds a cyclic two-player model. A state can only move to itself or its partner in a fixed pair. Rewards and transitions come from the table seed. Slot `j` has physical index `(seed + 3 × state + 5 × j) mod width`. One weight is zero. Others include a small positive value, an adjacent double near one, and positive integers with ties. Shuffle the supplied legal menu in each lane. The seed of that shuffle is independent of how many table rows we materialize beyond the reachable pair.

Run the following 17 cases at **both** 2 and 32 visits. The main nine cross three menu types with the three request shapes below. The remaining eight check the mechanism and its limits. The default width is 32 with eight legal actions, double precision, no root noise, and the recommended action.

| Suffix | Rows Requested | States in Table | Distinct Requested States |
| --- | ---: | ---: | ---: |
| 1 | 1 | 64 | 1 |
| u | 64 | 64 | 64 |
| r | 64 | 2 | 2 |
| p | 64 | 64 | 2 |
| l | 64 | 4,096 | 64 |

| Codes | Menu or Override |
| --- | --- |
| `s1 su sr` | All eight legal actions |
| `z1 zu zr` | Omit only the legal zero |
| `f1 fu fr` | All 32 slots legal and supplied |
| `sp` | Identical to `sr` with extra unreachable states |
| `sl` | Identical to `su` with extra unreachable states |
| `mr` | In the last row only, omit a positive weight |
| `qu` | Omit a positive weight in every row |
| `du` | All slots legal, omit the zero |
| `nr` | Add root noise with scale 0.875 |
| `hu` | Single precision |
| `tu` | Width eight with four legal slots |

`sr` can reduce 64 solves to two in B. `sp` disables this despite identical requests and must return the same results. `mr` still needs the packed prior plane for the whole batch. `nr` disables both the ranking index and repeated search. Both versions can share in `fr`. The large table `sl` must match the decisions, labels, and streams in `su`. Its 64 requests still use the first 64 rows. This case tests the eligibility boundary and larger table allocation, with no claim about a scattered working set.

Calculate [logical work](cases.py) directly from the source conditions. The planner has no custom budget per row. The [output type](../../../../../device/src/results.rs) supports gathering results. Thus the original plan can share preparations when the table has fewer states than the batch and the individual row has no exclusions or noise. A full batch can share solves only if no row has exclusions or noise and the table has at most half as many states as requests. The ranking index needs an unrestricted deterministic batch, at least as many requests as table states, and width at least 16. This includes `su` and `sp` in B and excludes `s1`, `sl`, and `tu` in both.

Report checked slots, exclusion vectors and indices, prepared starts, index eligibility, distinct rows to rank on the first call, packed prior entries, solved roots, and visits. These are counts inferred from the source. The worker checks each returned visit sum. It does not instrument the solver or measure bytes transferred. The first call pays for a new index if eligible. The controls `f1`, `fu`, and `fr` bypass the new scan. Use those cases to diagnose layout effects or background variation. The two physical libraries retain distinct crate names in both orders.

## Correctness and Clocks

Run both [workers](worker.rs) on the fixed checks first. Then use two fresh processes per panel, with four panels starting in each link order. Each process runs all 34 cases. Use one packed table per library per case. The first call to each planner comes before the warm blocks. This measures a fresh table and ranking cache within a running process. Exclude model construction, conversion, and planner construction.

For one row measure `Policy::act` including stream initialization. For a batch measure `reanalyze` through `BatchPolicy::act_batch`, including observation copies, stream setup, order checks, and result construction. Stop before comparing or releasing the returned decisions. The [same adapter](adapter.rs) checks every call for identical executed and recommended actions, visit counts, values, improved probabilities, policy values, and action values. Compare real fields by bits. After timing, require scalar and batch replay to agree on all fields and final random generators. Compare both report and stream fingerprints across orders. Before any registered process, create `started.json` exclusively with digests of the source, binaries, and commitments. Refuse another attempt for this registration. Keep worker output and errors privately if an attempt fails, including partial output on timeout. Never repeat or stop a run based on the clocks.

A block uses `X XYYX XXXX Y YYYY YXXY` or its complement. X denotes the first linked library. Choose the orientation of each pair of blocks with a random bit and reverse it in the second block. Use 32 blocks at two visits and eight blocks at 32 visits for a single root. Use two blocks for both budgets with 64 rows.

Charge and check both initial calls in each block, at positions one and ten. Leave them out of the ratios. The outside quartets balance linear drift and have two calls after the same source and two after the other source for each library. The middle quartets compare the same source in the middle two positions against its outer two positions. Every call in these quartets follows that source. These controls cannot identify code layout effects or remove longer carryover.

Report each process total for A and B from the outside quartets, the B/A ratio, both control ratios, and the first-call ratio. Correct the role reversal before aggregation. Each library has 25,888 timed calls including 544 first calls, 2,816 transition calls, and 11,264 control calls. With final replays these panels cost 9,704,480 visits in A and 9,029,920 in B. The separate fixed checks are outside these counts.

## Descriptive Screening Rules

Use exact ratios and the ordinary median of the eight panels in each order. Blocks within a process share a model and machine conditions. Report the worst process ratio and the count of panels with the same direction in both orders. No confidence level or statistical significance attaches to this screen.

- **Control.** Each source and order needs a control median in [0.95, 1.05] and at least six panels within [0.8, 1.25].
- **Safety.** Both warm medians must be at most 1.05. At least six panels must be at most 1.15 in both orders. Multiply the first-call ratios of the two orders within each panel and require the median product at most 1.44. A constant multiplicative penalty on the first position cancels in the product. Report both original medians and the product. There is no separate control for this first call. Flag a slowdown if controls pass, both warm medians exceed 1.05, and six or more panels are slower in both orders.
- **Gain.** Require both warm medians at most 0.90, at least seven panels below one in both orders, and at least six at or below 0.95 in both orders. Qualify only cases that remove a vector and pass all controls and safety checks.

Report local gains even if another case is unresolved. Advance the entire candidate to independent confirmation only if every case passes control and both safety checks, `sr` qualifies at both budgets, and at least one `s1`, `su`, `sp`, or `sl` case qualifies. One noisy control can leave the whole screen unresolved. The slowdown rule and the local gains remain separate. This experiment covers the paired CPU binaries and these input families. It cannot warrant a production default by itself.
