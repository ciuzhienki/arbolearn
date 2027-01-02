# Can a Single Learned Relaxation Save Search Work?

**Development protocol.** This protocol precedes opening any panel. The [mathematical examples](README.md) are public and excluded. Freeze the collector, verifier, settings, and seed commitments before collecting data. Changing a gate after seeing results requires a new study.

## Question and Domain

Can one cheap prediction reduce the number of prefixes needed to prove an exact plan, compared with simpler prices on the same resource search? Separately, what is the return at a fixed number of prefix visits? Is the saving enough to cover the price prediction and bound checks?

Use deterministic multistage allocation with two integer resources, all future offers visible, and no terminal payment. An action pays its gain and subtracts its costs. It is available only if both costs fit. The mathematical prototype permits idle at any index. Generated instances always put it first. No method may use the optimal solution as an input. Give every method the same complete arrays of rewards, costs, and capacities. Count any use of that information, including scans to obtain features or comparisons for initial ordering.

## Learning without Solved Instances

Let R be the sum of the maximum rewards per stage and Mⱼ the sum of the maximum costs per stage for resource j. For capacity Bⱼ use shortage pⱼ = max(0, Mⱼ − Bⱼ) / max(1, Mⱼ). The three inputs for each resource are

1. Its shortage pⱼ.
2. Its share of total shortage, zero when the total is zero.
3. The positive part of pⱼ minus the largest other shortage, taking the other shortage as zero for one resource.

Use a shared dot product with coefficients from zero through two in steps of 1/4. Multiply by R / max(1, Mⱼ). Round prices once to the nearest multiple of 1/256, breaking ties to even. The map treats a permutation of resources as a permutation of output prices. No state, task, or schedule identifier enters the fit.

G fits all three coefficients. For each grid point compute the mean over training instances of the root dual bound Uλ divided by R. Use the quantized prices before taking the minimum with U₀ or flooring the bound. Use the first minimizer in ascending lexicographic coefficient order. The generated tasks have positive R. This is a surrogate for proof cost. It can fail even if the bound is exact.

## Controls

Fit G, F, and P on the same 24 instances. Each gets 729 candidate vectors and one root evaluation per instance and vector. Time each candidate grid separately. Also report the combined time for exact selection across all three grids. No validation labels or prior exact solutions enter the objective.

| Name | Prices or Solver |
| --- | --- |
| Zero | Unpriced bound U₀ alone |
| H | R / Mⱼ times pⱼ, without fitting |
| F | Fixed normalized prices, R / Mⱼ times kⱼ / 13 for kⱼ from 0 to 26 independently |
| P | Tuned shortage rule, H times k / 91 for k from 0 to 728 |
| G | The shared three-coefficient rule |
| Axis | Optimize the root bound for each resource in isolation. Take the minimum of the two bounds and U₀ at every prefix |
| Iterate | Start from H and take eight price updates at the root. Keep the price with the smallest root bound, preferring the earliest |
| Exact | Independent dynamic programming over reachable pairs of remaining capacities and stages |

The normalized price multiplier for each resource ranges from zero to two for F. P can reach eight times the shortage. G can reach twice the sum of its three features. Report selected coefficients and how many touch the lower or upper grid endpoint. A solution on the boundary can signal an inadequate range. Never expand a grid after seeing this study. Matching the evaluation counts leaves different parameter ranges and model shapes. F's grid applies only to two resources.

Axis takes the upper convex hull of reward against cost at each stage. Sort the marginal segments across stages by decreasing slope. Take the first slope at which the accumulated resource cost would strictly exceed capacity, or zero if none. This is the smallest continuous minimizer. For a fractional price tick compare both adjacent ticks. Break ties downward. The discrete objective is convex. This implementation sorts at most twice as many segments as stages per resource. The independent reader checks zero and all adjacent ticks at nonnegative intersections of distinct slopes within a stage.

Round F, P, and H by the same rule as G. For Iterate start at the rounded H. Sum the resources D used by the first maximizing action of each adjusted stage in original input order. At step i from one to eight add (R / Mⱼ) × (Dⱼ − Bⱼ) / (i Mⱼ) to each current price, project to nonnegative values, and round before the next evaluation. Compare all nine bounds before flooring or combining with U₀. Use price zero whenever Mⱼ is zero.

All priced searches also retain U₀. All searches use the same greedy initialization, stage order, sibling order, and strict cuts from the [prototype](prices.py). The initial feasible plan selects the highest immediate legal reward at each stage, taking the first maximum. Exact breaks ties by the first action at each state. A cheaper direct solution counts even if G saves search work.

## Independent Inputs

- **Fit** uses 24 independent binary instances, 12 at each length. Use these only for the three fitted rules.
- **Development** uses 16 more seeds. Each seed gives paired binary lengths 14 and 18. A stage contains one job with reward uniform on integers 1 through 100 and two independent costs uniform on 1 through 40.
- **Transfer** uses 16 fresh seeds. Each seed gives lengths 10 and 12 with two mutually exclusive jobs per stage in addition to idle. Draw both from the same law independently. This changes the available choices and length together. It measures transfer to new menus within one family.

Each evaluation seed shares the shorter prefix and the two capacity fractions across both lengths. Sample each fraction independently and uniformly from 1/4, 1/2, and 3/4. Set Bⱼ to the floor of its fraction times Mⱼ for the current length. All draws precede search. Use independent random streams for jobs, capacity fractions, and timing order. Commit three independent 32-byte keys by SHA-256 before the fit. A stream uses Python `random.Random` with the unsigned big-endian integer of SHA-256 over the key, one zero-based byte index, and the ASCII stream name. Use the seed index for jobs and capacity. For each timing order use the plan index and the name `order_` followed by the phase. The shorter length comes first. Use separate keys for the three splits. Lock fitted choices before opening development. Transfer remains closed until the first decision and any authorized revision are frozen. No existing study seeds or held-out sets enter this design.

## What Counts as Work

Evaluate at 32 pops, 256 pops, and completion. A pop examines one feasible prefix, including a cut or a leaf. Count the root once. Cache the suffix table for the current plan only. Count price evaluations, menu scans, bound lookups, feasible and failed action checks, pending prefixes at interruption, and peak stack size. For every stop record the feasible action sequence, reward, upper certificate, regret, and gap. Count the terminal scan over pending prefixes separately. At completion compare the full sequence to Exact, including ties.

For clocks rerun each endpoint separately with the instance resident, otherwise starting empty. Include features, prices, suffix tables, a feasible incumbent, all search operations, and the final certificate. Give Zero a direct implementation without a second bound. Exclude input generation, serialization, and independent verification. Randomize the 21 method and endpoint combinations plus Exact within each instance for three repetitions. Include the retained controls below in the same shuffle if required. Record median wall time per instance and aggregate process CPU and wall time per phase. Report deployment time without fitting, data preparation, and fitting separately. Report a break-even count only for a positive time saving. Charge additional work for the full study separately from the work of one deployed policy. Record the compiler, architecture, load, and concurrency. Do not equate visits with equal time. These descriptive clocks do not determine advancement. Small absolute times are sensitive to timer noise. Exact uses a sparse recursive memo with the standard hash table and a constant digit table. Its timings describe this implementation alone.

For a deployment instance with n stages, let A count menu entries including idle. Count one feature pass over A items for H, F, P, G, and Iterate. Each root price trial reads A entries. Iterate takes nine trials. Axis scans 2(A − n) paid entries, sorts a pair per stage per resource, sorts two lists of hull segments, and takes two trials per fractional axis. Derive the hull lengths independently by counting distinct positive supporting slopes per stage. Do not estimate the standard sort's internal comparison count.

The suffix pass over A entries produces one score per action for Zero, three for Axis, and two otherwise. Write C for that count. Each pop reads C suffix values and performs C − 1 price dot products. At interruption each pending prefix costs another C lookups. The separate raw root diagnostic reads max(1, C − 1) suffix values. These are logical work counts, independent of compiler reuse. The additional initial ordering comparisons and feasible and failed action checks are in the record. Exact has no suffix pass. Report unique nonterminal states, memo hits, terminal calls, and transition checks for Exact. Do not compare its state count to traversal pops.

Each fitted method on each training instance reads A feature entries and scores 729A entries. A midpoint refit adds the greedy incumbent, the unpriced suffix, and an independent expansion to half depth. Each candidate then reads A entries once, computes 2A suffix scores, and tests every surviving prefix. Record the initial suffix cost, greedy checks, ordering comparisons, feasible nodes through the midpoint, attempted transitions, and feasible prefixes before the unpriced cut. Any cost recovery estimate for a revision must include both fitting passes. Report the number of survivors, empty sets, and candidate tests. All three grids pay these costs again. The phase clocks include independent verification separately.

## Screen and One Possible Revision

Require valid bounds, matching exact decisions at completion, and the fixed-pop dominance over Zero at all stops. Any violation blocks interpretation until resolved. Reconstruct every generated input and price and independently evaluate each incumbent. Check every reported certificate against the optimal value, including the zero-gap tie case in the tests.

For each seed average the two relative savings 1 − pops(G) / pops(control) at completion. Report means, standard errors, worst losses, and the two consecutive halves of eight seeds. Large slowdowns can dominate this asymmetric mean. Report ratios of totals and median ratios alongside it. Separately report the two lengths, finite-budget regret as a fraction of R and of the optimum when positive, exact hits, declines of at least 0.05 R, and the worst decline. Use the same pairing for clocks. Fit variability is outside these conditional comparisons. This small screen makes no safety or significance claim.

1. Verify the mechanism on development. Require a mean saving over Zero of at least 10%. The saving must be positive at each length and in both halves. This only rules out completely flat subsets because dominance over Zero is guaranteed.
2. Check what learning adds. Require positive mean savings against H, F, and P, with at least 5% against P. As a separate engineering condition require strictly fewer total pops than P over the entire split. The two conditions can disagree when long searches carry more weight in the total. Report Axis, Iterate, and Exact regardless of the result. A faster heuristic can preclude a deployment claim even when the mechanism works.
3. Allow one revision only if step one passes, savings against P are strictly below 5%, and G has a strictly lower mean normalized root bound than P on development. Use the fitting definition of the bound. Also report the gap after taking the minimum with U₀ and then after flooring. A difference in the raw bound can disappear at either operation. Failure against H or F alone, or of the total count alone, does not qualify. The sole permitted change is the fitting objective. On the original fit inputs, enumerate all feasible prefixes of length seven or nine, exactly halfway. Use no ancestor cuts. For each instance divide the count cut strictly below the initial greedy reward by the number whose U₀ at that depth reaches that reward. Count only additional cuts among those surviving U₀. Use zero for an empty denominator. Maximize the mean fraction. Refit G, F, and P on their original grids. Resolve ties by the original objective and then coefficient order. Report ties, including constant objectives. Stop if G's grid index stays fixed. Otherwise repeat the paired development comparisons including their clocks for the revised choices. Also retain the original G, F, and P observations without timing them again. Omit comparisons of wall time across phases. The revised G must strictly beat the original G and F in mean paired savings. It must save at least 5% against the original P and reduce total pops against it as well. All criteria against newly fitted controls still apply. Report both results and count all extra work. The decision to revise depends on these seeds, so reuse does not independently validate the revision.
4. Only a rule passing both checks can proceed to the separate transfer screen. Apply the first two checks without refitting. After a revision require the same checks against both versions of F and P on transfer. Execute each distinct rule and grid index once per repetition. A transfer failure limits the claim to binary instances. A timing or practical recommendation requires independent confirmation against the fastest relevant exact control, with new fits and a declared deployment volume.

Failing the first check, or failing the second without an eligible revision, stops collection. No phase here proposes to change a general-purpose search default.

## Reproduction

Build one serial worker using `rustc --edition 2024 -Copt-level=3 -Dwarnings -Coverflow-checks=yes worker.rs`. The collector requests this build at a new binary path. The first and all later receipts bind the worker digest, compiler, flags, source digest, and environment via the hash of the build record. This host record is separate from decision hashes so a new build can verify the same observations apart from timings. Use one logical CPU at low priority. If paused, resume with the same worker. Verify every completed receipt and retain its original observations and clocks. The collector checks CPU affinity and priority before compilation and opening each split. Publish logs and receipts by atomic rename. A log without a receipt retains the input and worker bindings, original measurements, load, session time, and checksums. Resume by verifying and checking this log without running the worker again. A partial write blocks further collection. A process interruption before the log exists requires restarting that phase if no partial file exists. Record each new session separately. The original phase clocks exclude any later verification attempts.

Hash every Python and Rust file here, the protocol, and the three key commitments before measurement. Each decision binds the previous decision, generated requests, exact observation arrays, fitted indices, and gate outcomes. Each stage must pass a full independent arithmetic replay before the next split opens. Publish only keys for consumed splits. The original archive check authenticates all compressed rows and receipts and rebuilds all tables. A fresh collection checks the same semantic hashes without timing equality.

## Changes before Data

Review identified that a preliminary correction at depth three would allow only eight binary prefixes. The midpoint permits up to 128 or 512, though ties can remain. We restricted the trigger to failure against P, clarified the timing and grid comparisons, and replaced a repeated intersection scan in the planned Axis collector with a sorted hull. The reference still checks all intersections. A second review added the total count requirement and retained controls to prevent automatic passage through a weaker refit. No development, transfer, or reserved data informed these changes.
