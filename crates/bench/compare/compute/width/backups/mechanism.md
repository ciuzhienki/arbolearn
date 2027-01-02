# Where Does the Highest Prior Lose?

This [post hoc reconstruction](cuts.py) uses the two blind panels of [Dots and Boxes](README.md). It reads the measured actions and seeds. It makes no new search requests. The first two cuts are estimates reconstructed from deterministic inputs. The worker did not log the cuts themselves.

## A Common Prefix

With the informed prior, 16 legal actions, and a budget of 32, the [schedule](../../../../../../src/alloc/_halving.rs) first spends one visit on each action. Eight survivors receive a second visit. Four receive two more each. All actions have positive priors. With one outstanding request, every cut compares equal completed counts. The game ends after 16 edges. After the first 16 visits every expanded path has depth one. After eight more it has depth at most two. The last eight visits cannot reach a terminal. No solver supplies proofs during play.

The first cut therefore uses the original estimate for each child. Each survivor's first reply takes a maximal prior in its shuffled order. Its value at the second cut is the average of that child's estimate and its reply's estimate. A successor shared by two replies can supply its cached estimate. **M, W, and T agree through this cut.** The [experimental backup](../redraw/redraw.rs) needs at least two completed outgoing visits at one interior decision to change the value.

The [root](../../../../../../src/search/_root/_ranking.rs) ranks candidates by log prior plus the [standardized multiplier](../../../../../../src/alloc/_noise.rs) times Q. The checker regenerates rollout scores by finding the last edge of each box. It uses the squared difference between child and parent predictions for each fresh evaluation. Because scores sum to nine, either player's coordinate gives the same square. A shared successor contributes once. We bound its contribution by the smallest and largest squared differences over possible parents. Both extreme multipliers yield the same set of four survivors on every start. Each pairwise score difference is affine in the multiplier. The checker requires separation away from rounding noise for distinct inputs and uses stored edge order on exact ties.

We checked all 256 blind starts with one and four continuations. Every one of the 1,536 measured actions across M16, T16, and W16 lies inside the corresponding reconstructed final four. All had a peak of four visits, full coverage, and work compatible with the prefix. These checks could miss an error that changes other survivors while retaining the chosen action.

## Early Elimination

The [table](../../../../measurements/samples.md) (`cuts.tsv`) restricts the counts to 148 starts with an immediate capture, each evaluated twice. The classification uses the exact optimal labels only after reconstructing the sets. It counts choices below the highest prior. Every such choice here paid less than taking the first highest prior directly.

| Method | Lower Prior | All Optima Lost at First Cut | Newly Lost at Second Cut | Optimum Still Available |
| --- | ---: | ---: | ---: | ---: |
| M16 | 68 | 34 | 28 | 6 |
| W16 | 88 | 34 | 28 | 26 |
| T16 | 133 | 35 | 28 | 70 |

The rows condition on different final choices. An optimal action other than the direct choice can survive. At 32 visits all 68 M cases also took a lower prior under T. At 128 visits M took a lower prior 36 times and T did so 73 times. Only 18 cases overlapped. The longer schedule has a different first cut. We do not reconstruct it.

On these 68 M losses, the direct action was optimal. A lower prior can win only if it overcomes the prior gap at a cut where the direct action loses, or at the final comparison if both survive. In either case its estimated Q must outrank the direct action despite a worse true return. The positive multiplier determines whether that error is large enough. Neither this observation nor changing the internal backup isolates how much improving the estimates would help compared with reducing the multiplier. In particular, the first two cuts removed every optimum in 62 cases before the internal backups could differ. A change confined to the final tie among the four visit leaders cannot recover those moves.

## Can the Library Read This Again?

On a retained tree, [Outcome::revalue_many](../../../../../../src/search/_outcome/_revalue/_many.rs) can compare several interior policies without any more evaluations. It returns prior, visits, original estimate, and alternative values per available visited root action. Use a separate root policy for each column. A [TreeProfile](../../../../../../src/root/_tree/profile.rs) can treat further turns by the original mover differently from replies by others.

There are three limits. First, [TreeRule::empirical](../../../../../../src/root/_tree/interior.rs) can count the prediction once with the visit rule. Greedy replay instead shares probability equally between tied best actions. Online M gives the prediction one vote and splits remaining weight among maxima in proportion to visits. Second, a fixed read cannot change the evidence collected under a different allocation. Third, [tree reads](../../../../../../src/search/_outcome/_revalue.rs) can reject repeated nodes. Dots has shared successors. The stored records contain action masks and peak counts but lack each edge's visits, values, and links. They cannot support a retrospective tree read.

A future test can save survivor lists, edge estimates, visits, and the multiplier at each cut, then vary the multiplier on the same estimates. Fresh paired searches would still be needed to measure how those changes affect later evidence.
