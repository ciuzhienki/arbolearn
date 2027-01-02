# Decision Costs on Public Maps

## Question

Can one CPU worker solve a public game exactly before a GPU returns the first move from recursive search K? Screen the [two finite games](../waves/world.md) separately on the [HW4](../../../../measurements/hardware.md) GPU. Evaluate 1, 64, and 1,024 roots separately. Compare rebuilding from public data and responding after preparation as different services.

## Registration and Inputs

Use one CUDA executable for both CPU and GPU methods. The registered build uses the [staging script](build.py) and cached offline dependencies. The Rust worker uses optimization level 3, 16 code generation units, AVX2, and FMA. Dependencies keep their original target features. To rebuild, run `python3 -BS build.py --work WORK --cuda --avx2 --glibc 2.39`. Check the host tests with `--check --avx2` and exercise `worker quick` with development seeds before registration.

Run `python3 -BS capture.py freeze KEYS --worker WORKER` before collection. Commit two independent 256-bit keys, the source inventory, the executable hash, and the observed system and board fields. Keep the [declared compiler and host settings](panels.py) separate from the observations. A repeat records its own executable and system.

Each panel gives four maps per game in the `0x78` prefix. Reject collisions. [The schedule](panels.py) shuffles the 24 cells in each panel and interleaves them in pairs alternating AB and BA. Complete both panels before inspecting outcomes. The map is the independent unit. Each group uses a new uniform permutation of root states and a key per root. Share prefixes across sizes and give every method the same ordered request. The largest Stations batch covers every possible start. Its repeated decisions share the same map and states.

## Methods

Each method receives the same public seed and host slice of root identifiers and keys. The builder exposes four map helpers in a temporary copy so that generating a table skips the reference solve. No planner receives evaluation labels.

| Method | Rebuild for Each Request | Resident Response |
| --- | --- | --- |
| `dp` | Build the table, solve all starts by integer dynamic programming, and select the requested actions. | Look up cached actions. |
| `lazy` | Generate the Stations fares. Prune continuations using [upper bounds](../gapnet/README.md). Restrict the second turn to needed positions. | Solve all starts once and look up cached actions. |
| `one` | Build the table. Maximize reward plus the successor forecast in player zero's units over every action. | Reuse the table and repeat the maximization. |
| `c32`, `c128` | Build the table and run [CPU K](../segments/kernel.rs) with 32 or 128 transitions per root. | Reuse the table and workspace. Build a new tree. |
| `g32`, `g128` | Build and upload the table, compute the depth bound, allocate storage, and run K. | Keep the device table and workspace. Upload new roots and build a new tree. |

K uses scale 0.25, the same forecasts and priors, and the [A and W reverse passes](../warp/protocol.md) on Tag and Stations respectively. The exact methods share a lookup routine after preparation. Their two clocks describe the same operation. The comparison covers these implementations. Tag solves all starts even for one request. Stations has a solver that avoids the table. Generating only reachable rows for K or one-step decisions could change these costs.

## Clocks

Feed `worker paired` one line per cell with the name, width, root count, map seed, and 64-bit order key. Run one warm group numbered zero and five measured groups. Shuffle all applicable method and service pairs together, then immediately reverse the order with identical inputs. Start with host inputs ready. Stop when the method returns the complete host vector, including synchronization and destruction of temporary state. Exclude request sampling, output formatting, and checks. Record every input and action.

- `fresh` rebuilds the same map in a warm process. Include construction, conversion, allocation, validation, and transfer. All methods share the process and allocator pools. Resident preparation occurs first. Kernel compilation can enter group zero. No clock establishes cold process latency.
- `resident` measures incremental cost. Record each preparation once in fixed order. The first GPU preparation can pay for context startup. Describe setup and warm calls separately. For an amortized estimate, add setup to the first measured forward call. Also add setup to all ten measured calls and divide by ten. Report medians across maps. These calls interleave other methods and use five different requests twice each. Neither estimate gates the comparison.

Use elapsed wall time as a cost proxy. Report named host and device array bytes per request, including the returned vector and excluding the common input slice. The [GPU wrapper](gpu.rs) uploads both root columns on each call. Initializing a map also stages copies of the table and initial workspace contents on the host. Their total byte volume equals the reported device bytes minus eight bytes per root. This extra traffic enters the relevant clock. The named host count omits those temporary copies. Counts include explicit stack arrays for the fare solver and exclude allocator pools. They cannot establish peak memory or system energy.

## Checks and Decisions

Rebuild each ordered input and verify the exact and one-step choices, breaking ties by first action. Check fresh CPU K against the [bisection policy](../waves/oracle.py) for each map, group, and budget. Check the first root. For larger batches also check the last root and a [predetermined internal root](results.py). Allow a gap of at most 1e-9 to the largest probability. Require identical actions in both orders and across shared prefixes. A service or CPU versus GPU discrepancy in K invalidates both services for that game, size, and budget across all eight maps, including ties. Check warm groups too. Never remove a map.

Score each measured request once in ticks of 1/32 under exact optimal continuation, including opposition in Tag. Report return, regret, optimal hits, losses of at least four ticks, and worst regret. For time comparisons take the median of the five paired time ratios per map. Each ratio divides the two methods' sums over both orders. Report ranges across maps. Descriptive batch times use the median over maps of each map's median half-sum. Ratios of these descriptive times do not determine the outcome.

Apply the following screen independently to each game, size, service, and GPU budget.

- Stop if one fixed exact method takes at most 80% of GPU time on every map. Only if the same method clears both budgets can it dominate both measured GPU paths in time and first-action quality. For resident service this covers incremental time alone.
- Consider further study only if GPU time is at most 80% of each exact method's time and at most 80% of matching CPU K time on every map.
- Veto further study if one fixed alternative, either `one` or CPU K at the other budget, has time ratio at most one, no greater mean regret, and no greater frequency of four-tick losses on every map. Use all five measured groups per map.

A veto or any remaining case is inconclusive. Do not infer equivalence or extend sampling. Limit the complete paired worker process to 180 seconds including startup and output. A timeout, failed check, or incomplete capture precludes conclusions from the prefix. Preserve the attempt without retrying the panel for a result.

Only a surviving case warrants independent calibration, new validation maps, and sealed confirmation panels. That comparison would need UCT, PUCT, Regularized, both Tracking caps including the [faster candidate](../tracking/mask.patch), maximum backup, Flat, direct prior, and the present controls. Match actual delivery time and bound memory before comparing quality. Keep any trained leaf experiment separate and charge its labels.
