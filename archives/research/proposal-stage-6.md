# Proposal: Visits in Flight and the Interior Rule

Written on 14 December 2026, after the matches of `experiments-stage-6.md` and `experiments-strength.md`. It states where the library loses to `medit`, what other engines and the literature do at that point, and which changes follow, each with the test that decides it. The standard it follows: if the library plays worse than `medit`, the design is not yet good enough.

## Where the Library Loses

All matches below use the network `checkpoints/go9` on 9 by 9 Go, with `medit` as the reference. Each 200-game rate has a standard error of about 3.5 points.

| Setting | Result | Reading |
|---|---|---|
| Tracking below the root against PUCT, both in the library | 32.5 % and 37.0 % | The default rule of interior nodes is far weaker with this network |
| Halving at the root and PUCT below, against PUCT everywhere | 54.0 % | The root rule costs nothing |
| One visit per batch, equal visits (D1) | 51.0 % | The search rules agree |
| Packets of 8 against packets of 1, the library against itself (D2) | 47.0 % | Packets cost the library a few points at most |
| One visit per batch against `medit` with batches of 8 (D4) | 61.0 % | Batches of 8 cost `medit` more than packets cost the library |
| Packets of 8, one thread, equal visits (EV2) | 48.0 % | Even within noise |
| Packets of 8, two threads, equal visits (EV3) | 43.0 % | Weaker by the rule |
| Two threads, equal time, 500 ms per move | 41.5 % | Weaker by the rule, with 12 % more positions evaluated per move |

The largest gap is the first. The matches against `medit` configure the library as `medit` searches, PUCT at every node, but by default the library tracks the improved policy below the root, and that rule loses 13 to 18 points of win rate, about 90 to 130 Elo, to PUCT with this network. The network learned from the visit counts of PUCT (`src/mcts/_search.rs`, `policy`, in `medit`), while Gumbel MuZero trains on the improved policy it tracks (Danihelka et al., ICLR 2022), so the comparison may favor PUCT; it is still the gap a user of the library meets with networks like this one.

The second gap appears with a second batch in flight. With one batch in flight the packets of the library play at least as well as the batches of `medit`; with two they do not. At equal time the library evaluates 12 % more positions per move than `medit` and should, at equal strength per visit, score above 50 %.

## What a Second Batch Does to the Packet Rule

The library counts visits in flight in the exploration term only and keeps values frozen, the rule of WU-UCT (Liu et al., ICLR 2020, `arXiv:1810.11755`), of the unscored virtual visits of Leela Chess Zero, and of the virtual mean of Cazenave (`arXiv:2104.04278`). Under PUCT the index of an edge is `Q + U`, and visits in flight shrink `U` toward zero without touching `Q`. Once the value of the best edge exceeds the index of every sibling, no number of visits in flight turns the next packet away from it. A second packet routed while the first is in flight follows the same line down to the leaves that the first requested, meets them, and the library then spills the visits to the other edges of that node: the siblings of those leaves, with small priors, deep in the line.

Counters in a copy of the library measured this in Go (`experiments-stage-6.md`, a repair of the second batch). Without a virtual loss, 7.3 % of the visits the library placed met a request in flight and spilled, and 3.0 % more returned from a fresh leaf, which takes one visit of those that reach it, and spilled to its siblings. Both counts include the case within one step, where a later round of spill or a packet that reaches a node twice meets what an earlier part of the same packet requested, so they bound the effect of the second batch from above. With a virtual loss of −1 the two shares fell to 0.7 % and 0.3 %.

Two remedies follow from this account, and the evidence does not yet say which one the library needs: change the values that selection reads, or keep them and stop spilling visits at the point of collision.

## What Other Engines and the Literature Do

| Source | Visits in Flight in `Q` | In `U` | A Visit That Meets a Pending Leaf | Evidence |
|---|---|---|---|---|
| ELF OpenGo (Tian et al., ICML 2019, `arXiv:1902.04522`) | One loss per visit times a constant | Counted | Not stated | Constants 0.1, 0.2, 0.5, 2, 3, and 5 against 1 won 22, 37, 49, 32, 36, and 30 % (Table 1) |
| AlphaGo (Silver et al., Nature 2016) | Three losses per visit | Counted | Not stated | The constant 3 of the paper |
| KataGo, `cpp/search/searchexplorehelpers.cpp` | Utility moved toward a loss by `vl / (vl + max(0.25, weight))` | Counted | Not checked here | `numVirtualLossesPerThread = 1`; self-play runs `numSearchThreads = 1` per game with 128 games at once (`cpp/configs/training/selfplay1.cfg`) |
| `medit` | One loss per visit | Counted | Ends the batch | The reference |
| Leela Chess Zero | Unchanged, an unscored virtual visit | Counted | Counted as a collision, kept in flight; the batch ends at a cap of collision events or visits | Its documentation: more reasonable nodes, "less efficient in avoiding collisions" |
| Leela Chess Zero, a design note on batching in waves | Unchanged | Counted | Collided visits gather again from the root; after some rounds the batch goes as it is | No variant of virtual loss raised its batches past about 1800 |
| Batch MCTS (Cazenave) | Unchanged, a virtual mean | Counted | Each descent that ends at a pending leaf adds visits on its whole path; descents restart from the root, up to 500 per batch | Batches of 32 in Go: the virtual mean won 97 % against sequential PUCT where his virtual loss, which adds visits without results, won 79 % |
| WU-UCT | Unchanged | Counted | Not applicable | UCT with rollouts, on Atari and a commercial game, without learned priors |
| Particle MCTS (Oren et al., `arXiv:2605.08982`, 2026) | Stochastic selection with sequential Monte Carlo weights | Not applicable | Duplicates evaluated once and weighted | Reported to outperform the heuristic baselines |

Two families work in practice. The Go engines, AlphaGo, ELF OpenGo, KataGo, and `medit`, count a visit in flight as a loss, with a weight between 1 and 3 losses per visit, and ELF OpenGo found 1 best among seven weights. Leela Chess Zero and Cazenave keep values unchanged but never spill a colliding visit sideways: it stays counted in flight on the path it took, and the next descent starts again from the root, where the inflated counts divert it at the shallowest node whose siblings are close. The library does neither: it keeps values unchanged and spills at the deepest node. KataGo also avoids the question in self-play, with one search thread per game and many games filling the device.

## Proposed Changes

Ranked by the size of the gap each addresses.

### 1. The Rule Below the Root with Networks Trained on PUCT

**Finding.** With this network, PUCT below the root beats tracking by 90 to 130 Elo, and halving at the root with PUCT below plays at least as well as PUCT everywhere.

**Proposal.** Recommend halving at the root with PUCT below for networks trained on visits of PUCT, and make tracking the default only where it is shown at least as strong, with a network trained on improved policies or an evaluator without learned priors. The documentation should give this result for either choice of default.

**Test.** None now. A network that `medit` trains on the improved policy of the library, if it ever does, decides the question.

### 2. Visits in Flight: Two Candidate Designs

**A. A virtual loss.** A visit in flight counts as one loss for the player to move in the value that selection reads: `q' = (N q + F w) / (N + F)` for an edge with `N` completed visits, value `q`, and `F` visits in flight, with `w` the worst utility for that player, and `q' = w` when `N = 0`. Under PUCT this is the existing option `loss` set to the worst utility. Stored values never change; the loss lives only in the snapshot that allocation reads. It gives up the principle of packet semantics that visits in flight change where the search looks but not what it believes.

**B. Collisions counted on their path.** Values stay frozen, as now. A visit that meets a request in flight, and a visit that a fresh leaf returns beyond the one it takes, no longer spills to the other edges of that node. It stays counted in flight on the edges of its path until the batch returns, and goes back to the driver, which routes the returned visits once more from the root with those counts, as Leela Chess Zero and Cazenave do. When a round places nothing new, the batch goes as it stands, as in `medit`; the driver needs no constant for this, since every round either places a visit or ends the batch. Lateral spill stays for illegal edges and for the quotas of halving, where correctness needs it. This keeps the principle of packet semantics and changes only the policy of spill. Without the counts on the path, a returned visit would follow the same line again and collide again.

**Parts that are hypotheses.** For A: extending the loss to the completed values that tracking reads, so that an edge with visits in flight loses target mass, and making A the default. For B: whether the counts on the path, which do not correspond to evaluations, distort the next batches, and what its smaller batches cost in throughput. Each needs its own check before it ships.

**The weight of A is not a tuned constant.** One assumed loss per visit is the unit that ELF OpenGo chose and confirmed against six other weights, and the worst utility comes from the game: games that declare `utility_range` give it, and for the others the configuration names it.

### 3. The Packet Limit Follows the Search, Not the Budget

**Change.** The cap on visits in flight, now a thirty-second of the larger of the remaining budget and the visits of the root, follows the visits the search has completed and is expected to complete. Under a time control a nominal budget of 100000 visits now lifts it to 3125, and a budget of 800 with a large kept tree holds it near 12; neither tracks the search.

**Test.** Unit tests of the cap; no match.

### 4. Later: Batches Chosen Jointly

Particle MCTS samples many lines at once from a stochastic improved policy and weights duplicates instead of avoiding them, with guarantees of policy improvement. It fits the packet design better than either remedy above, and `docs/open-questions.md` now holds it, deferred, as the principled successor once the practical gap is closed.

## Order of the Tests

1. The sequential test at equal time now running plays design A under PUCT, as the existing option `loss=-1`, against `medit` (`experiments-stage-6.md`, sequential test at equal time). It accepted 50 % after 480 games, 244 wins, 50.8 %, from 46.4 to 55.3 %. Design A brings the library within 5 points of `medit` at equal time, which is not the same as equal to it, since the library evaluates 12 % more positions per move.
2. Once the machine is free, and before any other match in Go, the Othello endgame harness of the second stage runs with two batches in flight in four settings, namely one visit per batch, the current rule, design B, and design A, at budgets 256 and 1024, on the CPU. If the current rule falls below one visit per batch there, the harness sees the mechanism and chooses between A and B; if it does not, it cannot see it, and one match in Go chooses. It ran on 14 December 2026 (`experiments-stage-6.md`, designs A and B on Othello endgames). The current rule lost at most half a point with two batches in flight, so the harness does not see the loss of Go; but the virtual loss cost up to 3 points with four batches in flight, where design B, built as the setting `Spill::Root`, did no worse than the current rule at any depth and lost the least of the three with four. Design B therefore went to the match in Go. Under the defaults of the library, tracking below a root of halving, B and the current rule lay within half a point of each other at every depth.
3. One sequential test at equal time against `medit` for the design chosen, whatever the outcome of the first test. If that test accepts 45 % or reaches its cap, design A alone is not enough, and the second step decides whether B is. Design B, as `spill=root` in `medit`, accepted 50 % after 200 games, 117 wins, 58.5 %, from 51.6 to 65.1 %, against the 50.8 % of design A over 480 games; the rate of a sequential test that stopped early runs somewhat high.

Each match is a sequential test of 50 % against 45 %, in blocks of 40 games, with early failure at a log-likelihood ratio of −1.56 and acceptance at 2.94. Matches that vary one setting after another at 200 games are no longer run; they decided nothing at differences of a few points. Pairing openings, each played twice with colors swapped, would cut the games each test needs; `medit match` does not pair them yet.

## Recommendation

Design B, the setting `Spill::Root`, closes the gap with `medit` in Go: 58.5 % at equal time, where the current rule scored 43.0 % at equal visits with the same two threads (EV3) and 41.5 % at equal time. It keeps values frozen, and so the principle of packet semantics, and on the Othello harness it played as many optimal moves as lateral spill or more in 22 of 24 settings of packet size, batches in flight, and rule below the root, while the virtual loss of design A cost up to 3 points there. Its price is smaller batches at large packets, by up to 11 % at 16, 22 % at 32, and 32 % at 64 (`experiments-stage-6.md`, design B at larger packets), because it no longer fills a batch with the siblings of leaves already requested.

The original rule would keep B optional. Three choices remained. The library could use B for all packets, trading batch size for accuracy in Go. It could use B only up to 16 visits, where batch sizes stay within about 10 %. It could also keep lateral spill and recommend B for pipelines like `medit`. Making B the default would replace the decision of lateral spill in `docs/design/allocation.md` and its parameters, change `docs/design/details/routing.md`, `docs/parameters.md`, and the glossary, and the behavior of every `medit` player written as `mcts:` without `spill=`, so recorded commands would need `spill=lateral` to stay reproducible.

The parts of the library that read visits in flight were reviewed for B. The stop when decided and the completed new visits of a root under halving read only placed visits, through `placed_in_flight`, since held visits will never complete on their edge. PUCT, tracking, and the check of halving that a candidate is saturated read all visits in flight, held ones included, on purpose: the held counts are what turns the next route away from the line, and a candidate with held visits below it is not saturated. Cancelling releases held visits before it returns placed visits to the budget.

Design A stays an option, `loss`, for users who want the rule of the Go engines. The rule below the root, change 1, remains the larger question for networks trained on PUCT.

## Decision

On 14 December 2026 design B, `Spill::Root`, became the default for every packet size. The experiments whose recorded results came from lateral spill set `Spill::Lateral` explicitly. For change 1 the library stays general: tracking stays the default below the root, PUCT is a first-class option, and the documentation of `Interior` recommends PUCT for networks trained on the visits of PUCT. The matches of 200 games in the rule of play performance gave way to sequential tests, written in `docs/verification.md` before the runs that check the exit gate of the sixth stage under the new default.
