# Can Public Moves Reveal a Change of Policy?

Only information available before a live decision can support an alarm. A search simulation, a different player's move, and a future score cannot supply the observed player's next choice. When a change happens after the final observation, two otherwise identical histories induce the same decision under any detector. The study measures detection of departures from a **specified uniform policy**. It makes no claim about improved play, adversary strength, or changes between arbitrary unknown policies.

## Observable Data

Use standard Othello and eight by eight Hex without swaps. The monitored side is drawn before play. Start from the initial board and keep every game. An opportunity is a turn of the monitored player with at least two legal moves. Forced turns including passes advance the game and count toward costs. They never contribute evidence. Observe at most 24 opportunities. The game can end earlier. A fresh game always starts a fresh test.

For each game type and independent stream, hide a change point C from the detector. Draw it by taking a random 64 bit word modulo nine. After C opportunities alter the monitored policy for the rest of the game. The other side always plays uniformly except in a separate control. Play every scenario on a separate board, sharing the initial seat, C, and tapes across scenarios within a stream. No detector observes another scenario, a random word, C, or the policy label. Draw one independent coin word and one action word per ply in the ideal model.

The null concerns the conditional distribution given the entire observed past of one game, the current board, and the legal set. Legal squares are sorted by row major index. With m choices and zero based rank r the null probability is

```text
p0(r) = (floor(2^64 / m) + indicator(r < 2^64 mod m)) / 2^64
```

This is the exact law for one fresh uniform word reduced modulo m. It permits adaptive play by the other side. If the assumed policy is wrong, or observations were selected by later outcomes or game length, the null need not hold. In the actual benchmark the recorded seeds and generator are deterministic. Independence and the conditional null are assumptions of the ideal experiment. A recorded deterministic tape does not prove either assumption.

## Predictions and Stopping

Prepare the complete preferred sets for each expert before observing the choice. Compute four scores on every legal square in both games.

1. Squared distance from the center.
2. Squared distance from the last placement by either side, constant before the first.
3. Number of adjacent friendly stones.
4. Number of adjacent opposing stones.

Use the eight surrounding squares for these two counts in both games, independent of the connection rules. For each score use both signs and either its maximum or its top quarter. Include ties at rank ceil(m / 4) counting from the best. These 16 experts have equal initial weights. An expert with k preferred squares gives probability 1 / (4m) to every move and an additional 3 / (4k) to each preferred move. The separate Rim detector uses the same formula with border squares as its sole preference, falling back to all legal squares if none qualify.

For each expert, multiply wealth by the ratio of that predicted probability to p0 for the observed action. A single start s holds its initial unit until the first opportunity after s. Mix puts equal capital on starts 0 through 8 and all 16 experts. Rim uses the same start mixture with its one expert. At each opportunity release one unit per expert for the next start if available. Update the sum of released wealth for each expert in a single multiplication. Include unreleased capital when comparing the total to 40 times initial wealth. First uses start zero. Tuned selects one fixed start per game on independent tuning data. All four tests use the same threshold and each stops on its first crossing. Continue generating the shared record for the other policies and work accounting.

Round each updated wealth down in units of 2⁻³² using integer arithmetic. Cap each component at 40 × 16 × 9 units of original capital. Under the null the conditional expectation of the ratio equals one, since the predicted probabilities sum to one before the observation. Transfers from unreleased capital preserve the total. Rounding and capping can only decrease it. Stopping this nonnegative process at its first crossing or the 24th opportunity, whichever comes first, bounds the probability of any alarm by 1 / 40. At game end hold the process constant. The bound is per detector and episode. Repeated tests across episodes, an estimated reference, and selection of successful histories require separate analysis.

## Scenarios

In each rule that maximizes a score, choose among tied best squares using the action word modulo their count. Use the following six alternatives for development and confirmation.

- Rim prefers the outer rows or columns.
- Inside prefers the other squares.
- Neighbors maximizes adjacent friendly stones minus adjacent opposing stones.
- Near minimizes Manhattan distance to the last placement. On an empty board use uniform play.
- Weak uses Neighbors on one coin parity and uniform play on the other.
- Local maximizes captures in Othello. In Hex maximize friendly stones among the six Hex neighbors plus one for a square touching a goal edge of the mover.

Test two more alternatives on the new panels only. Treat them as descriptive transfer checks. Diagonal prefers the three diagonals with row and column differing by at most one. Pressure minimizes the next side's legal placements in Othello. In Hex it maximizes distinct adjacent opposing chains, with connectivity defined by the six Hex neighbors. Neither detector sees these features as such. These two alternatives receive no tuning or change of threshold.

The two null controls keep the monitored player uniform throughout. Both sides stay uniform in Plain. In Other only the unmonitored player switches to Rim after C monitored opportunities. This changes the distribution of boards while retaining the conditional null. No traces are rejected or replaced. Charge missed detections, including games ending too soon, to the full denominator.

## Pilot and Selection

The first pilot used 1,024 streams per game starting at 317,000,000 for Othello and 317,100,000 for Hex. A mixture over all 24 starts detected 879 of 1,024 late Rim changes on Othello within 16 opportunities. It found only 63 Local changes. We narrowed the prior to the stated range of change times. The second pilot used 2,304 streams per game starting at 318,000,000 and 318,100,000 respectively. It cycled across C from zero to eight. Both pilots used floating point updates.

The second pilot's average timely rates across the six alternatives for Mix and the best single start were 58.40% and 56.52% for Othello and 78.99% and 76.28% for Hex. The paired standard deviations were 0.0975 and 0.0954. At 8,192 streams a standard error would be about 0.0011 under those variances. This ignores selection, correlated alternatives within an episode group if measured separately, and uncertainty about the effect. Pilot streams count only as development. The unseen checks and performance under weaker changes have no power guarantee.

Use 2,048 new streams per game to select Tuned. Maximize the total number of detections within 16 opportunities after the change over the six development alternatives. Prefer the earliest start on a tie. Count all nine candidates including First. Lock both choices before generating either blind panel. Keep every method and both games even if selections coincide.

## New Panels and Decisions

Use independent panels A and B, each with 4,096 streams per game. Detection is timely if the **first** alarm occurs strictly after C and no later than C + 16, even if the game ends before the full horizon. Earlier alarms, no alarms, and late alarms are failures for this endpoint. Report early alarms, detections by C + 8, and short records separately. For the null, count any alarm by game end or opportunity 24. Count each stream once per game and comparison. Give all six development alternatives equal weight within a stream. Never treat their correlated outcomes as six independent trials.

Use one family of ten directional tests with total error 0.05. Within each game require all five of the following.

1. Mix timely rate above 50% on average across the six alternatives.
2. Mix minus First above 0.005.
3. Mix minus Tuned above 0.005.
4. Mix false alarm probability below 5% on Plain.
5. The same on Other.

For the last two use the negative alarm indicator. Let X be the individual stream statistic in [−1, 1]. Under the null that its mean is at most b, the nonnegative factor 1 + (X − b) / 2 has expectation at most one. Given a fixed selected start and independent streams, require the product of these factors over both panels to exceed 200. Markov's inequality bounds the error by 0.005 per test. Report a conservative lower limit by inverting the same test on a grid spaced at 0.0001, using exact integer products. Also require both panel means strictly above the margin. Report false alarm limits on the original scale. Claim an overall advantage only if all ten pass. Other measurements, including results per individual alternative, are descriptive.

## Records and Accounting

Commit source and worker digests and local stream commitments before tuning. Use disjoint seeds for every game and panel and exclude pilot seeds. Preserve all game paths, counts, first alarms, and costs. Report actual plies, opportunities, feature evaluations, wealth updates, and elapsed time. Distinguish shared collection from costs if each detector stops separately. Report the additional cost of trying nine start times. No tree search or model calls are required. Check independent samples of the paths and exact products, replay the archive from a separate copy, and inspect no new outcomes until both panels finish. Infrastructure failures permit a retry with the same tasks. Revised methods after inspection require fresh panels.
