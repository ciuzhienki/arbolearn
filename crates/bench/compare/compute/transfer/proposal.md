# Proposed Check of When to Trust a Transferred Route

We wrote this proposal after reading the [blind comparisons](../../../measurements/samples.md) (`contrasts.tsv`). The [subsequent protocol](trust/protocol.md) records the revisions, seed commitments, and decision criteria for the [new results](trust/README.md).

## Isolate Delivery from Protection

On Shift, structural correspondence succeeded even when the source reward had moved. Test whether a player can withdraw confidence in a particular destination while retaining other useful commands. Keep the same fixed cue predictor in all methods. Count an intercepted delivery as a delivery. A change in the guard's behavior alone should supply no direct evidence against a route.

For each destination on the sampled graph, let `m` be the fraction of successful source attempts aiming there, with one prior success and one prior failure. Pool target attempts by intended destination under the sampled transitions. After `n` target attempts with `s` deliveries, compare two predictions.

- The target prediction is `t = (1 + s) / (2 + n)`.
- The source prediction is `u = (2m + s) / (2 + n)`.

Begin with equal weights on the two predictions. Rank plans with their weighted mean in the [existing rule](protocol.md#policies-and-costs). After observing the attempted route, multiply each weight at its destination by that predictor's probability of the outcome **before** updating the counts. Normalize the pair. No other destination receives a vote. On ambiguous correspondence or absent source data use the target prediction. Report whether low scores on routes that have never paid in training prevent the player from trying a newly rewarding route.

## Controls and Costs

Choose a common cue window and exploration bonus on development histories. Validate fixed source weights of 0, 0.25, 0.5, 0.75, and 1. Include the best constant mixture, the target prediction alone, two learned slots, and a rule that permanently drops the source prediction on the first miss. Retain the fixed control on all blind tasks.

Keep two cost comparisons separate. When source experience and its transition probes already exist, each player pays 98 fresh probes plus three steps per stage. Starting from scratch, transfer also costs 170 source steps. In a separate setting that permits target practice before play, let the target baseline spend up to 168 of those steps on 56 complete practice attempts using only delivery feedback. Leave two steps unused and report them. Record setup, ranking, predictions, and play separately.

## Independent Evaluation

Use disjoint development, validation, and two blind panels. In each panel pair histories, permutations, probes, cues, guards, and slips across policies. Keep 12 and 48 stages. Independently vary whether rewards move and whether the guard changes. Hold out the new rewarding destination and the guard schedule from validation. Include both instructor qualities. Use fresh permutations and preserve every abstention.

Use the paired mean return per stage within a history as the unit of inference. On moved rewards require improvement over the selected constant mixture. Require a loss smaller than 0.05 relative to the target baseline on moved rewards and to the constant mixture on unchanged rewards. Apply the limit to the adjusted confidence bounds. Repeat the severe loss checks by instructor quality. Report the time to first delivery at the new destination, repeated attempts at the old one, and results before and after each guard reversal. Keep the new method experimental if either independent panel contradicts the claimed direction or if any safety check fails.
