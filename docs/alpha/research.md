# Deciding Which Planning Ideas to Pursue

The [five levels for library changes](foundations.md#what-can-enter-the-library) govern what users can rely on. A separate decision governs the next experiment. A method can fail a release test and have a strong case for more research. This approach applies prospectively. The thresholds and outcomes of completed studies stand.

## Three Goals

| Goal | What Counts as Progress | Next Decision |
| --- | --- | --- |
| Improve decisions today | Lower total cost or better actions for an existing use, with clear failure bounds | Test a small change against the shipping code, including recovery and explicit user choices |
| Find a better algorithm | A reproducible advantage under the conditions that should produce it, with a credible way to retain it elsewhere | Measure the size of the opportunity, then try to break the explanation |
| Find a better architecture | Remove a dependency or share work across several operators while preserving specified outputs | Test independent implementations, memory traffic, scaling and the conditions that require sequential feedback |

One example separates [generation and policy improvement](../design/details/planning-operators.md). Test whether an immutable set of outcomes can drive more than one improvement rule without another model call. Compare the result of each rule to its own independent reference. A correct parallel calculation of a weak policy can validate the architecture. Choosing that policy for users requires separate evidence.

## Research Stages

| Stage | Question | Evidence for Further Work |
| --- | --- | --- |
| Mathematical feasibility | Which claim can fail? | A derivation with explicit assumptions or a falsifiable hypothesis and a small oracle |
| Mechanism | Does the proposed effect occur where expected? | An interpretable positive case, a control that removes the mechanism, and a case that exposes a limit |
| Potential | How much could the effect matter? | A useful achievable bound, trend, or saving after allowing for costs and realistic alternatives |
| Engineering | Could the benefit survive implementation? | Measured bottlenecks, a credible cost model, and a path to test on the intended hardware |
| Generalization | Does it travel? | A frozen comparison on independent instances, tasks, and budgets with uncertainty and adverse cases |
| Product | Should a user rely on this? | Evidence appropriate to the proposed library level, including complexity, compatibility, and maintenance |

The first four stages allow exploration without a win over the default. Measure the default where it answers the question. An oracle upper bound can rule out a particular effect size. A large upper bound alone does not demonstrate that a practical algorithm can attain it. Keep a positive example separate from an estimate of its population frequency.

## Two Budgets

**Running a decision.** Charge model batches and rows, simulated transitions and partial work, allocation, planning, and readback. Include label generation, tuning, training, warm-up, and recovery where applicable. Separate serialized latency from throughput, CPU time, and peak device memory. A reserved second core has an opportunity cost. Use a fresh comparison at matched wall time or memory to claim parity on that dimension. Equal rows alone establish neither. Report the least expensive alternative that reaches each quality level. Leave an entry open if measurements do not bracket it.

**Developing a method.** At registration name the mature and new implementations, available oracles, implementation checks, tuning trials, and separate budget for a correction. Give each promising new family a reference calculation, a test suited to its proposed advantage, and a chance to fix an identified defect. Use development data for that work. Give competing methods equal access to information and the same tuning allowance within each comparison. Record past optimization of the incumbent separately. Unknown historical effort stays unknown.

Decide in advance which observation justifies spending the correction budget. Keep failed attempts and freeze a new version before retesting. If a change uses validation outcomes, treat those outcomes as development from then on. Claims on the revised method need unused evidence. Report all named comparisons, including those that did worse. A correction does not renew a supply of blind panels.

## Allocation for the Next Cycle

| Work | Share | First Question |
| --- | ---: | --- |
| Existing search | 15% | Can a cheaper path preserve every returned field, including sampling and restrictions? |
| Learning and training history | 20% | Can a learned operator reuse expensive information with one deployment model? |
| Recursive and particle planning | 25% | Can corrected proposals retain predictive paths and control bias over many steps? |
| New mathematical approaches | 15% | Which generators and improvement rules can share evidence, and when does sharing fail? |
| GPU execution | 15% | Can the same graph support host and device trees at comparable cost on new inputs? |
| Earlier negative results | 5% | Did a specific constraint mask an effect large enough to matter? |
| Systems and maintenance | 5% | Can a source checkout and an archive checkout independently verify their claims? |

These shares reserve research effort. They are not observed utilization. The two independent planning lines together reserve 40% of the whole cycle outside the existing search interface. An experiment has one primary charge even when it informs several decisions. Record CPU seconds, device time, and development comparisons separately. Do not buy idle capacity to fill a percentage. Keep a promising line's opportunity to correct a fault even when another line finishes first.

## Interpret a Joint Screen

Keep the registered outcome. Report each component separately, with the conditioning variables, failure count, and denominator.

1. Check the requested result, including action choices, full labels, and the random streams used in collection. A numerical violation can invalidate a speed claim about the original operation.
2. Separate preparation, the first use, repeated use, disposal, and the full application. Include both orderings and same-source controls. Report which batch sizes gain enough to matter.
3. For a joint requirement, count opportunities to reject even a stable method. Under independence with individual false rejection probability q, the chance of at least one rejection among n checks is `1 − (1−q)ⁿ`. Shared seeds, machines, and processes make independence a strong assumption. Report the pattern of failures and possible confounding when the joint null lacks calibration.
4. Separate the evidence for a saving from the evidence for its mechanism. A repeatable improvement can merit further engineering even when an attribution test fails. A failed control weakens the timing comparison. The [worked diagnoses](diagnoses.md#repeated-roots) preserve both the original decisions and the narrower claims.

## Diagnose a Negative Result

Record one claim at a time. Use **continue** for an effect worth pursuing, **correct and retest** for a named defect or missing control, **defer** for missing evidence or conditions, and **retire** only for a sufficiently tested, narrowly defined proposal. A deferred claim needs a review trigger. Record the following before withdrawing support.

1. State whether the failure concerns a theorem, estimator, implementation, measurement, or use case. Name any known defect and its effect.
2. Compare development effort and fixed baselines. Identify privileged information, discarded predictions, and charges missing from a matched call count.
3. State which intended advantage was present. List missing conditions such as long horizons, many actions, costly inference, or parallel environments.
4. Quantify the best possible improvement when available. Distinguish lack of statistical power from evidence against a useful effect. Separate gains, bad tails, additional knobs, and maintenance cost.
5. Check contrary evidence from a paper or an independent implementation. Name a concrete observation that would change the decision.

The [diagnoses](diagnoses.md) apply these questions to current examples. A different random seed tests repeatability on the same family. To test transfer, keep a separate family outside both tuning and method design and record when its identity or outcomes first influenced a choice.
