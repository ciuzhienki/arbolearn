# Least-Squares Policy Iteration with Missing Actions

**Stop before H14 retraining.** Least-squares policy iteration (LSPI) cycled at
four of the 128 primary stops. These involved three of the 64 independent
histories. Every design in the run had rank 18 and every completed linear solve
passed the numerical checks. The failures occurred during policy improvement.

The [protocol](protocol.md) tests a single feature set, penalty, and iteration
budget on two small tasks. It scores all 30 observed anchor states equally.
One or two actions per state have training support. All three are legal at
evaluation. No held-out coordinates, transfer tasks, or neural models enter
this screen. The decision concerns this development budget only.

## Primary Results

Eight-step fitted Q iteration (FQI) had the highest control mean in all eight
cells. Each control is fixed over the 32 histories in its cell. Differences
below are LSPI minus FQI for the one-action histories.

| Task | Stop | Stable | Mean Difference | Worst Scored | Cycles |
| --- | --- | ---: | ---: | ---: | ---: |
| Recovery | Early | 32 | +0.004246 | −0.021841 | 0 |
| Recovery | Late | 30 | unavailable | −0.010994 | 2 |
| Throughput | Early | 31 | unavailable | −0.003337 | 1 |
| Throughput | Late | 31 | unavailable | −0.003337 | 1 |

The only complete primary cell had eight wins, 15 ties, and nine losses with
paired standard error 0.005870. Its point estimate exceeds the +0.0005 useful
gain threshold. The other three cells lacked a deployable policy on at least
one history. Their means and standard errors stay blank in the comparison
(`NA`). The oracle upper bound allows optimal return on each failed fit.
Observed worst cases and severe counts describe scored pairs only. No scored
primary pair lost 0.025 or more against FQI. This cannot establish zero risk.

All two-action fits succeeded. Mean differences for Recovery were −0.000108
and −0.000012 at early and late stops. Throughput tied on all 32 histories
at each stop. The two stops and two masks reuse samples within each history.
They do not provide four independent replications.

[Summary](../../../../measurements/samples.md) (`summary.tsv`) reports return, optimal regret, suboptimal decisions,
and choices without local support. [Contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) includes all
four controls. [Diagnostics](../../../../measurements/samples.md) (`diagnostics.tsv`) records rank, iteration count,
condition number, and residual. The [cell decisions](../../../../measurements/samples.md) (`decision.tsv`) and
[spending rule](../../../../measurements/samples.md) (`budget.tsv`) retain every failed fit.

## What Changes with Shared Features

[Lagoudakis and Parr](https://www.jmlr.org/papers/v4/lagoudakis03a.html)
solve a projected equation for each fixed policy, followed by greedy
improvement. Here each evaluation adds a unit diagonal shift on cumulative
sums. Solving for a fixed policy gives no guarantee of a stable greedy policy.

* With separate features by stage and forward-only transitions, the system
  is block upper triangular. At stability, back substitution gives the same
  solution as backward fitted Q with matching weights, penalty, actions, and
  ties, invertible blocks, and no clipping. The [backward study](../backward/)
  also clips values, which can change this equivalence.
* Unshifted independent indicators for every observed state-action pair with
  full coverage recover the empirical Bellman equations after dividing each
  row by its count. Here missing actions require decisions beyond local
  support. Local and Pooled plan from empirical outcomes. Quadratic projects
  the Local scores after planning.
* The two linear methods share six coefficients per action across stages and
  anchors. A stable LSPI solution satisfies the fitted Q fixed-point equation
  when the greedy action attains the maximum. Eight finite fits can still
  differ from policy iteration. The [exact examples](test_lspi.py) show a
  case where stage sharing reduces return from 7/16 to 5/16. They also show
  a valid one-action design of rank 15 and a singular shifted evaluation.

## Additional Diagnostics after Collection

[Exact replay](../../../../measurements/samples.md) (`cycles.tsv`) used integer elimination and rational back
substitution on each policy of the four cycles. The repeated periods were
4, 2, 5, and 3. The smallest top-two action gap within those cycles was
0.000832, well above the tie tolerance. `first_seen` counts solved policies
before the repeated policy first appeared, with the starting policy at zero.

An [exploratory comparison](../../../../measurements/samples.md) (`exploratory.tsv`) of FQI against the strongest
empirical planner in each cell gives primary mean gains from +0.03725 to
+0.06027. The worst paired loss was −0.16073. There were three and two losses
of at least 0.025 in Recovery at the two stops, then one and zero in
Throughput. The two stops can include the same history. This comparison
suggests checking tails before promoting FQI. [These analyses](followup.py)
were added after the run and leave the registered decision unchanged.

## Cost and Scope

The run used 1,681,290 distinct outcome draws and 2,242,320 training reads.
The worker saw layout, action, signed reward in cents, successor, and stop
markers. The tape was buffered in memory. The readouts use cumulative counts
through the current marker with no horizon input. They refit at both stops.
This measures a pause with time to solve. The costs of maintaining constant
readiness after every observation remain unmeasured.

On one Linux x86-64 logical CPU on [HW4](../../../../measurements/hardware.md), median stop time
including linear setup was 25.825 µs for LSPI and 14.641 µs for FQI.
LSPI used 831 solves and FQI used 2,048 with one factorization per stop.
The [costs](../../../../measurements/samples.md) (`costs.tsv`) charge each method the same 4.191 ms of accumulation
once over the whole run. `standalone_ns` adds setup and readout including
numerical checks, trace retention, and greedy extraction. The [worker elapsed
time](../../../../measurements/samples.md) (`stages.tsv`) also includes process launch, tape I/O, and serialization.
Sampling, scoring, and independent review are separate. Timings are descriptive
for this observation budget and machine.

Training counts take 90 × 3 signed 32-bit integers. At a stop the two linear
methods also build 18 × 18, 30 × 18, 18 and 30 × 6 binary64 entries for the
shifted Gram matrix, successor terms, reward vector, and features. Solver,
trace, and tape storage are additional. One fitted linear model needs 18
binary64 coefficients (144 bytes) plus feature construction for a new
decision. At the 30 known states any method can instead serve a 30-byte
action table. The measurements include no claim about interpolation accuracy
or a fixed-time speed advantage.

## Reproduction

The protocol and [root commitment](commitment.sha256) were fixed on
2026-12-29 at 17:08:06 UTC. The [implementation lock](lock.sha256) followed
at 17:14:59. Collection began at 17:15:15, fits were sealed at 17:15:18 and
review completed at 17:15:28. The [root](../../../../measurements/samples.md) (`seeds.tsv`) was released afterward.
These are local timestamps. The hashes establish file identity.

Use Rust 1.101.0 and Python 3.11 or later with their standard libraries.
The recorded run used Python 3.15.3 on CPU 7 at nice 15. From this directory,
run the following in a shell pinned to one available CPU.

```sh
sha256sum --check checksums.sha256
sha256sum --check lock.sha256 protocol.sha256 commitment.sha256 source.sha256
out=$(mktemp -d)
rustc --edition=2024 -C opt-level=3 --test worker.rs -o "$out/tests"
"$out/tests" --test-threads=1
python3 -BS test_lspi.py
mkdir "$out/data"
cp seeds.tsv "$out/data/"
python3 -BS collect.py "$out/data"
python3 -BS review.py "$out/data"
python3 -BS summarize.py "$out/data" "$out/tables"
python3 -BS followup.py "$out/data" "$out/tables"
for name in budget contrasts cycles decision diagnostics exploratory summary
do
    cmp "$name.tsv" "$out/tables/$name.tsv"
done
```

[Review](review.py) regenerates the tape from integer probability ratios,
recounts both prefixes from scratch, uses 44-digit Gauss--Jordan reduction,
checks each greedy trace and propagates occupancy forward to verify returns.
A fresh replay on the recorded environment reproduced the tape, all worker
outputs except timers, scores, and every deterministic table. Numerical
diagnostics may vary across platforms. [Original record hashes](records.sha256)
refer to the retained run including timings. Fresh timing files will differ.
