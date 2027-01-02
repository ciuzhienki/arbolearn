# Does Leaving Out One Round Improve the Decision?

**The same vote helped with shared outcomes and hurt with independent outcomes.** Neither control task showed a reliable advantage over choosing the highest sample mean. Keep the vote as a diagnostic. A larger budget can still lower its expected return.

## Hold Search Work Fixed

Use the [same eight proposals and fresh trials](../protocol.md). M takes the first highest mean, D drops an unfinished round before taking M, and V selects by visit count. At a complete round all three agree.

Unlike [voting at earlier budgets](../../../../cartpole/priors.md#voting-at-five-budgets), L removes each observed round in turn. Each reduced table casts one vote for its first highest mean. Removing a short final round only changes the slots that received an extra visit. The slot with the most votes wins. Break ties by the full mean, then original order. Keep repeated actions in separate slots.

The [probe](../../../../../../../crates/bench/compare/settled/sweeps/partial/omit/vote.patch) merges prefix and suffix `BranchSamples` and checks every omitted mean against direct replay. Scoring needs linear work and storage in the number of visits, plus the independent replay check for this test. All rules pay for the same episodes and model calls, even if D ignores the tail. The overlapping votes share observations. Sampling one ballot uniformly (U) has exactly the expected return of M with one fewer complete round when whole rounds are exchangeable.

## Change Only the Correlation

Each proposed slot independently chooses the safe or risky action with equal probability. The safe action pays 6. Risk pays 10 on a fair coin and zero otherwise. Shared gives all risky slots the same coin per round. Sequential gives each slot an independent coin. The [exact calculation](../../../../../../../crates/bench/measurements/samples.md) (`exact.csv`) uses rational arithmetic.

| Mode | Rounds | M | L | L − M |
| --- | ---: | ---: | ---: | ---: |
| Shared | 4 | 5.68604 | 5.68604 | 0 |
| Shared | 5 | 5.65503 | 5.81006 | +0.15503 |
| Sequential | 4 | 5.25667 | 5.12745 | −0.12922 |
| Sequential | 5 | 5.34663 | 5.33376 | −0.01288 |

Three heads in five shared trials give both actions a mean of 6. Omitting a head makes the safe arm win. Omitting a tail favors risk. L chooses safe by three votes to two in a mixed menu. This fixes the [four-to-five drop](../README.md#check-an-exact-counterexample), but L falls from 5.87207 to 5.68604 between three and four rounds. Raising the chance of heads to 0.7 makes risk worth 7. The same tie decision now costs L **0.15314** on average at five rounds.

With independent trials, two risky copies can win different ballots. On Sequential seed 28,503,005 at four rounds M picked safe slot 0. Omitting rounds in order gave slots 5, 0, 6, and 5. Risky slot 5 won with only two votes. The [enumerator](../../../../../../../crates/bench/compare/settled/sweeps/partial/omit/exact.py) counts which ballots remain available to safe. At four rounds a risky copy with two heads competes on the two ballots that omit tails. The first such copy gets both. A later copy can take votes from safe on other ballots. Three heads shut safe out entirely.

## Test the Frozen Rule on New Roots

Reuse the two original panels for comparison. Reserve two new panels of 64 roots starting at 28,503,000 and 28,504,000. Freeze L before collecting them. Test both modes at 32, 33, 36, 39, 40, 128, 129, 132, 135, and 136 visits. Average these 20 results within a root first. The table reports unconditional returns and paired standard errors across roots. The two control tasks use 64 separate evaluation starts per root. Binary returns use the true arm means.

| Task | Panel | M | D | V | L | L − M ± SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Binary | 1 | 5.585 | 5.583 | 5.623 | 5.609 | +0.023 ± 0.011 |
| Binary | 2 | 5.533 | 5.531 | 5.546 | 5.562 | +0.029 ± 0.010 |
| CartPole | 1 | 234.89 | 234.86 | 195.78 | 234.78 | −0.11 ± 0.22 |
| CartPole | 2 | 249.45 | 249.24 | 195.29 | 249.41 | −0.05 ± 0.06 |
| Pendulum | 1 | −933.48 | −935.17 | −1,114.19 | −935.43 | −1.95 ± 1.44 |
| Pendulum | 2 | −905.58 | −904.51 | −1,078.17 | −901.64 | +3.94 ± 1.98 |

Binary L − M was +0.06094 on both Shared panels and −0.01406 and −0.00313 under Sequential. In control, M already avoids V's restriction to the most visited slots. Voting changed fewer than 3% of M's actions in each new control panel. Some changes were costly. At 36 Shared visits on CartPole seed 28,503,038, return fell from 217.89 to 87.02. At 32 Sequential visits on Pendulum seed 28,504,044 it fell from −1,337.90 to −1,723.45.

The [panel table](../../../../../../../crates/bench/measurements/samples.md) (`panels.csv`) includes all four seed blocks, separate modes, and complete and partial budgets. G spreads mass uniformly across tied full means. U scored below M in every task and block when averaging all budgets. The [case table](../../../../../../../crates/bench/measurements/index.md#budget-settled-sweeps) uses the [original seed masks](../README.md#read-the-files). C and `base` denote M and L respectively at the initial `8k` visits. At `r = 8` a full extra round counts toward D. The minimum and its first seed refer to L − M.

## Reproduce

Run the [combined check](../../README.md#reproduce) from the repository root. It applies the original [vote patch](../../../../../../../crates/bench/compare/settled/sweeps/partial/omit/vote.patch) with GNU patch before adapting the [recommendation check](../README.md#reproduce). It compares the first 29 columns on both original panels to all 7,680 earlier records, then verifies the old summaries and masks alongside the new panels, cases, and exact probabilities.

```sh
scripts/bench/settled-sweeps
```
