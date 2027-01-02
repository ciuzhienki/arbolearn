# Pool Ticket Slots Within One Root

## Reason for the Follow-Up

Before hardware timing, two of the [original six pages](protocol.md) needed host fallback. Each had a single list longer than 64. A strict five-page resident result at 256 roots is therefore unavailable under that protocol. Preserve its original rule. Keep the key, all six pages, their elapsed times, and their failures. Treat pages 2 and 4 as known inputs to this second test.

## Change Only Storage and Work Distribution

Allow the four lists to share 256 slots per root. Concatenate them in order. Never clip, sort, or redraw tickets. Positions, the paid set, query answers, and the sampling stream remain fixed. Keep the same estimator and the same three schedules. A list can now have up to 253 tickets on the GPU. Integrate it with `ceil(L/2)` points, in groups of at most 32 points. At each point multiply over the entire list and exclude a single copy of the current action. Only the integration points are split. Accumulate the contributions to each sparse correction and its scalar. Include every tail slot. The longer quadrature table is resident. Record its memory and charge its initial upload in setup. The input and output sizes per root must stay unchanged.

Route a root with more than 256 tickets to the original host evaluator. For independent lists with stopping probability s the exact probability of this event equals the chance of fewer than four successes in 256 independent Bernoulli trials. State this probability separately from the observed fallback count. A hard upper bound on work remains unavailable.

## Decision

Before timing, test list lengths 64 and 65, total lengths 256 and 257, and a 253-ticket list. Recover every index from the packed input. Require the CPU simulation and GPU outputs to meet the [same numerical tolerances](protocol.md), including the scalar and updated logits. Recheck all original CPU cases against their earlier output digests after factoring out shared code.

Repeat the original timing procedure only for 256 roots on the two known pages and three new pages. Use indices 6, 7, and 8 with the same seed rule. Freeze both builds before generating those pages. Report every comparison. Require **all three new pages** to stay resident and meet the 0.8 ratio against the faster control for the signed student step. Keep the two known pages descriptive. This tests feasibility after a specific repair. It provides no independent evidence for the original 256-root gate or the full training loop.
