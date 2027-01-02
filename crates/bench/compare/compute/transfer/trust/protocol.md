# When Should a Destination Lose the Player's Trust?

We [proposed](../proposal.md) revising trust independently at each destination after seeing failures in the [previous game](../README.md). Test whether predictive evidence can limit negative transfer when the reward changes. Distinguish the cost of using archived source experience from collecting everything anew. This is a new local commitment on the same graph family. No earlier history or saved trajectory enters these trials.

## Paired Histories

Keep the [source protocol](../protocol.md#histories-and-correspondence), independent local labels, and seven probes per edge on each graph. Fit two slots to all 24 source attempts. Use the same delivery and guard payments, paid only after the third action. Players see their own outcomes. The guard and flip probabilities stay inside the environment. Only the source instructor knows its own rewarding routes in advance.

Cross each reward map with both guard schedules. Use a common target permutation, target probe sample, practice sample of attempted actions and slips, and eight random tapes per horizon across policies and conditions within a history. Each condition starts with fresh counts. Play 12 or 48 stages, divided into thirds. Each stage has an independent fair public cue.

| Split | Unchanged | Moved | Constant Guard | Changing Guard | Flip Rate |
|---|---|---|---:|---|---:|
| Development and validation | A and B | A and D, or B and E | 0.70 | 0.80, 0.20, 0.20 | 0.05 |
| Both blind panels | A and B | A and E | 0.78 | 0.85, 0.15, 0.60 | 0.09 |

The guard probabilities give the chance of protecting the highlighted lane. Development includes a move to D, which has two entrances, and a move to E, which has one. On the blind maps, the A and E combination is new within this study. Each map has two paying routes. The preceding study already used that combination. All laws are public. Only the new seeds stay hidden. This tests a change before play. Only the guard's policy changes during play.

## Decisions

Group local strings by their nominal destination under the modal target transitions. Use the source match to pool source attempts aiming there. Let `m` be their delivery rate with one prior success and one prior failure. With no observations or failed correspondence set `m = 0.5`. Among `n` earlier attempts at this nominal destination in the target, count `s` deliveries. An intercepted delivery counts as a success for estimating these rates. A slip stays charged to the intended destination.

- Target predicts `t = (s + 1) / (n + 2)`. Source predicts `u = (s + 2m) / (n + 2)`. Compare five fixed mixtures `(1 - w)t + wu` with `w` in {0, 0.25, 0.5, 0.75, 1}.
- Evidence starts each destination at equal weights. After delivery multiply the weights by the previous predictions `t` and `u`. After a miss use their complements. Normalize the pair and update the counts. Other destinations keep their weights.
- Drop uses Source until the first miss at that destination and Target thereafter. Slots uses the previous Full prior, one on transferred strings and half elsewhere, with the same target counts. Practice uses Target after the extra experience below.

Use the [fixed guard predictor and ranking rule](../protocol.md#policies-and-costs). On development search windows of 1, 4, and all observations and bonus coefficients of 0, 0.25, and 1. Maximize Target return averaged over six conditions per horizon. Break ties by shorter window then smaller coefficient. Use that choice in all transfer comparisons to isolate the delivery estimate. Also try Evidence with every coefficient at that window. Choose one coefficient on development for a separate sensitivity check. Tune Practice independently on the same development grid. Select the best fixed mixture on validation by the same mean, favoring smaller source weight in ties. Freeze each choice before the following split.

## Two Costs

With existing demonstrations and source probes, transfer costs 98 target probes plus three primitives per stage. With demonstrations alone, add 98 source probes. A new fit adds another 72 source steps. Reusing a full fit for `K` targets costs `98 + 170/K` setup steps per target. Target alone costs 98.

In a separate setting with access to target practice, allocate another 168 steps to Target before play. Cycle through nominal destinations in order of the first local string reaching each one. Cycle through strings within a group on successive visits. Only Practice sees the resulting 56 delivery indicators. No guard is present in practice. Reset the guard predictor before each live tape. Share this batch across tapes. Practice costs 266 setup calls. Leave two calls unused. Report setup, play, and eight string scores per stage separately.

## Commitments and Decisions

Use seeds 7610000 through 7610031 for development and 7620000 through 7620095 for validation. Use two independent panels of 384 blind histories each. Multiply the first six bytes of a local 32-byte draw in big-endian order by 65536 to obtain the first seed, then increment. Check that no split overlaps the previous study. The raw SHA-256 commitments have no external custodian.

- A uses `61c8ff6094473ecb0f8d8758ac8ab8c7e3de51aef816485be83b72e35893c683`.
- B uses `1e0c8b7b5a3b4d9414f3abd8523e424124a1c8b5c884c7b89bf97377f983e200`.

Freeze the protocol, implementation, and analysis before development. Inspect only status and timing until both blind panels finish. Pair return per stage on the same tapes, then average within history. Pool 768 independent history differences. Use approximate two-sided normal intervals with Bonferroni correction across 40 comparisons at family error 0.05. Include a separate family of exact median intervals by binomial ranks at the same level as a check for skew. Apply decisions to the mean.

Require the lower bound and both panel means above the stated margin. Superiority uses zero. For preservation tolerate half a point over a whole tape, less than the gap between even an intercepted delivery and a miss. The margin per stage is `−0.5 / horizon`. A zero standard error can only pass preservation when all paired tapes tie. A selected mixture at an endpoint remains the specified comparison, including any duplicate of Target.

- Reuse has 32 comparisons. Require Evidence to beat Target on unchanged rewards and preserve its return on moved rewards. The three other controls are the selected fixed mixture, Drop, and Slots. Require preservation on unchanged rewards and superiority on moved rewards against each control.
- Starting from scratch has eight comparisons. Require preservation against Practice on every condition and horizon.

Call a loss severe if it exceeds 12 points in cumulative return averaged over the eight tapes. Within each instructor quality require the exact one-sided binomial upper bound on this rate to stay below 5%, using error `0.05 / 80`. Evaluate the two settings separately. Report wins, ties, losses, worst losses, severe tapes, return by third, and delivery rates. When B moves to E, count initial source attempts at E, the first delivery at E (horizon plus one if absent), and attempts aimed at B beyond the first on each tape. Keep the methods experimental. Independently reconstruct training, decisions, payoffs, and costs.

## Protocol Changes

The draft had 20 comparisons, pooled practice by string, and used a common bonus without a sensitivity check. Design review added direct tests against Target, Drop, and Slots, a separate Practice fit by destination, a second development move, median intervals, and the exploration check. It also tightened both loss limits at 48 stages and specified ties. We kept the initial seed commitments and made these changes before running any development histories.
