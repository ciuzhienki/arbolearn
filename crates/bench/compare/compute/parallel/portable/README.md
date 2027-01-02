# Sparse Menus on a Second CPU

**The [patch](../menus/menu.patch) passed the [independent screen](../../../../measurements/samples.md) (`confirmation.tsv`) for the CPU planner.** At two visits per root, 64 different Othello positions took 10.6% and 12.2% less warm time in the two link orders. All eight panels improved in both orders. Both versions solved all 64 roots. At 32 visits this saving fell to 2.5% and 0.7%. Omitting an action from every menu often cost extra at the smaller budget. A restriction in just the last row still left a saving.

The result supports removing the redundant mask after validating the observation. Keep duplicate rejection and treat every legal zero as part of the support. The improvement applies to a specific request pattern. The [shipped examples](#application-boundaries) provide little evidence about its frequency in production.

## What Changed

The [first screen](../menus/README.md) used synthetic tables on x86-64. This [confirmation](protocol.md) used native Othello transitions on AArch64, eight new panels, and reversed physical crate names. A is the original CPU planner. B checks whether the supplied actions exhaust the legal slots before constructing an exclusion list. Both see the same packed tables, search budget, streams, and shuffled legal actions.

The [case table](../../../../measurements/samples.md) (`cases.tsv`) uses median warm elapsed time ratios B/A within each order. Savings are the [median paired differences](../../../../measurements/samples.md) (`sensitivity.tsv`) per batch in microseconds. Joint wins and losses require the same direction in both orders.

| Requests | Visits | A First | B First | Wins | Losses | Warm Saving | First Saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct `su` | 2 | 0.894 | 0.878 | 8 | 0 | 45.77 | 48.75 |
| Distinct `su` | 32 | 0.975 | 0.993 | 7 | 0 | 58.27 | 54.35 |
| Repeated on large graph `sp` | 2 | 0.899 | 0.895 | 8 | 0 | 37.94 | 35.94 |
| Repeated on large graph `sp` | 32 | 0.979 | 0.991 | 8 | 0 | 47.39 | 48.05 |
| Repeated on small graph `sr` | 2 | 0.339 | 0.338 | 8 | 0 | 244.53 | 247.22 |
| Repeated on small graph `sr` | 32 | 0.053 | 0.054 | 8 | 0 | 3,006.55 | 3,011.07 |
| Last row restricted `mr` | 2 | 0.870 | 0.877 | 8 | 0 | 47.19 | 47.82 |
| Last row restricted `mr` | 32 | 0.973 | 0.995 | 6 | 0 | 48.25 | 69.09 |
| Omit a zero `zr` | 2 | 1.021 | 1.012 | 0 | 5 | −4.63 | −8.17 |
| Omit a zero `zr` | 32 | 0.992 | 1.006 | 0 | 0 | 6.88 | −17.66 |
| Omit a positive `qr` | 2 | 1.012 | 1.021 | 0 | 7 | −6.22 | −22.72 |
| Omit a positive `qr` | 32 | 0.990 | 1.009 | 0 | 0 | 1.28 | 8.53 |

All 12 cells passed controls and both safety gates. Five qualified for gain, including the primary `su` at two visits. The large repeated case barely passed there with a median of 0.89931 against 0.90 in the first order. The same-source controls cannot rule out persistent layout effects. The two binaries stay fixed across the eight panels. These are descriptive screens.

The [logical work](../../../../measurements/samples.md) (`work.tsv`) explains the difference between the two repeated cases. Tables with 13 to 27 states let B reuse an existing optimization that solves the same root once and gathers 64 reports. With 1,221 to 1,321 states that path and the ranking index are both unavailable. The same repeated requests still produce identical outputs. Removing one positive action in just the last row also disables compression. B prepares two starts in that case and retains the packed prior plane.

When every row omits an action, both libraries construct 64 exclusion lists. B also scans up to the final legal slot in each row. At two visits, omitting the zero slowed both orders on five panels here and [all eight earlier](../menus/README.md). Omitting a positive yielded the largest first-call ratio in the [archived clocks](startup.sha256), 1.474, on panel `a` with B first. The opposite order on that panel was 0.681. The median paired product was 1.126 and the median ratio of sums was 1.062. First use includes the first search on a fresh packed table, with construction outside the clock. A passing product can hide a fixed delay.

The [ordinary shortlist](../../../../../device/src/plan/start.rs) and the [ranking index](../../../../../device/src/table/order.rs) both compare stored positive weights directly and preserve slot order at ties. Thus adjacent stored weights cannot become a log-space tie through this switch. Conversion to single precision can already have tied two weights. Both paths see the same converted values. Noise disables the index. The public probes covered adjacent weights, noisy ranking, and single precision with and without compensated backups.

## Application Boundaries

All 512 sampled roots have three empty squares and two positive weights. Among them 226 have two legal placements and 286 have three, including a legal zero. The graph uses 65 slots. The restrictions are controlled interventions on the first root. This setup favors sparse support and shallow search. It provides no direct timing estimate for wider support, distinct restricted roots, materializing a neural model, or GPU execution. A caller that can safely pass unrestricted [roots directly](../../../../../device/examples/othello.rs) already avoids building these observation masks.

A post hoc illustration uses two measured batch types at two visits. Suppose each warm `su` batch saves 45.77 microseconds and each `qr` batch costs 6.22 extra. The break-even share of `su` is 6.22 / (45.77 + 6.22), about 12%. Using first calls gives 22.72 / (48.75 + 22.72), about 32%. These plug-in scenarios combine medians and assume constant savings. They do not estimate a deployment average.

The following counts come from the example sources, without collecting user data.

- [Iteration](../../../../../device/examples/iteration.rs) supplies two of two slots for all six greedy calls. The [lake](../../../../../device/examples/lake.rs) and [distillation](../../../../../burn/examples/distill.rs) teachers see four of four at every live observation, including all 8 × 128 training requests in distillation. [Boundary moves](../../../../../envs/src/grid.rs) stay legal. Each stochastic action has at most three outcomes. All these calls bypass the scan.
- [Latent turns](../../../../../burn/examples/latent_turns.rs) makes one packed decision per legal history whose remaining pile is not a multiple of three. Starting from both players at every pile size gives 2, 4, 8, 14, 24, and 40 histories for piles of six down to one. Each count adds two starts to the histories arriving from one or two stones above. The planner therefore receives 76 requests. Forty supply one legal action in two slots, already masked by the [network](../../../../../device/src/nn/_latent/network.rs) before [live planning](../../../../../device/src/planner/live.rs). All forty are scalar forced moves. Their latency remains unmeasured.

## Cost and Checks

Each library had 3,648 timed calls. All decision fields matched by bits. Scalar replay checked complete random states, and [fingerprints](../../../../measurements/samples.md) (`checks.tsv`) matched across all 96 paired cells. Including panel replays outside the clocks, A used 4,386,816 [logical visits](../../../../measurements/samples.md) (`decision.tsv`) and B used 3,701,376. All 685,440 saved visits come from `sr`. Adding the scheduled clocks gives 6.647 seconds for A and 5.567 for B. This includes controls and transitions and weights cases according to the protocol.

The [serial run](../../../../measurements/samples.md) (`runtime.tsv`) used 15.442 child CPU seconds in 15.908 seconds elapsed, including the two preliminary checks. The separate final [preflight](../../../../measurements/samples.md) (`probe.tsv`) took 3.173 seconds. Cross-compilation of three libraries took 82.902 seconds and the final pair of links took 30.847 seconds. Earlier links and public probes used another 27.614 and 2.367 seconds respectively. See the [reproduction instructions](replay.md) for the publication command issue and offline verification.
