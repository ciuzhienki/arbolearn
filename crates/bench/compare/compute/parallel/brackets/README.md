# A Tighter Test Changes Which Scans Qualify

**Keep both Newton and Jacobi as controls.** With a fixed work allowance Newton qualifies where the other methods fail. With the same number of dependency stages Jacobi also qualifies. This is an [informed follow-up](protocol.md) to [the original screen](../temporal/README.md). Its original engineering test failed. The revised bounds justify testing both methods on new inputs. The test for an advantage specific to derivatives still fails. Neither result measures speed.

## The Decision That Changed

In Switch, the current state incurs a varying cost and changing state costs half a unit. Take penalty 1/4. On the longer chain, four Newton updates already gave small errors and no wrong greedy actions. The original bounds on both quantities in the table exceeded their thresholds.

| Quantity at 2,048 Steps | Threshold | Original Bound | Revised Bound | Largest Observed Error |
| --- | ---: | ---: | ---: | ---: |
| Absolute raw value | 0.0001 | 0.0190963 | 0.0000093900 | 0.0000060612 |
| Action probability | 0.00001 | 0.0000375600 | 0.0000093900 | 0.0000018764 |

Either change alone would leave this case ineligible. Applying both tests to the same 2,016 original schedules raises the count meeting the accuracy criteria from 611 to 643. Twelve of the new passes had exceeded only the value limit, twelve only the probability limit, and eight both. All original controls received the same changes. Among another 5,216 fixed schedules, 84 also changed status. All 2,620 qualifying results have zero unresolved nonstructural greedy choices under the real arithmetic test. These are overlapping computations on 64 fixed models. Their counts are descriptive.

## Work or Dependency Stages?

The [first qualifying Jacobi iterations](switch.md) on the two long Switch instances are 72 and 78. In both cases the work of four Newton updates would allow only 11 Jacobi updates. The stage allowance would allow 72 and 88. Each paired solve evaluates two states, including final readout.

| Steps | Method | Updates | Paired Solves | Work Units | Stages | Worst Executed Return Error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Serial | 0 | 512 | 512 | 512 | 5.68 × 10⁻¹⁴ |
| 512 | Newton | 4 | 2,560 | 9,197 | 99 | 1.79 × 10⁻⁹ |
| 512 | Jacobi | 72 | 37,376 | 39,929 | 99 | 4.45 × 10⁻⁷ |
| 2,048 | Serial | 0 | 2,048 | 2,048 | 2,048 | 3.41 × 10⁻¹³ |
| 2,048 | Newton | 4 | 10,240 | 36,845 | 121 | 1.51 × 10⁻⁶ |
| 2,048 | Jacobi | 78 | 161,792 | 172,025 | 111 | 1.11 × 10⁻⁶ |

At 2,048 steps the counts are about 18 and 84 times the serial work. The accounting records derivative evaluations separately. As a sensitivity check, charge g extra units per derivative, or `8Hg` for four Newton updates. At g = 1 this gives 13,293 and 53,229 units, over `24H` at both lengths. The joint limit is `g ≤ 12,307/16,384`. Even the higher work allowance buys only 19 Jacobi updates. A count of dependency stages assumes enough parallel workers. Neither measure determines wall time.

At the longer horizon, the probability bound at Jacobi update 78 is about `9.991245 × 10⁻⁶`, close to the limit. An [independent integer check](switch.py) encloses the real bound strictly below that limit. Both alternative scans fail at all counts through four on these cases. At the two smaller penalties Newton still makes wrong choices at four updates. Eight Newton updates exceed the original work allowance even if all answers are accurate.

The [full comparison by horizon](../../../../measurements/samples.md) (`limits.tsv`) gives −1 for no qualifying count within that allowance. The [fixed schedule decisions](../../../../measurements/samples.md) (`summary.tsv`) keep the original column order. [Potential by method](../../../../measurements/samples.md) (`gates.tsv`) counts families passing both large horizons with at least two penalties. Stay and Flip merge in the distinct column. The original family count gives three for Newton and Posterior at four and eight updates. The derivative is not necessary for that result. The work and stage columns list the inverse penalties passing the added Switch comparison. No method earns a deployment recommendation.

## Why the Bounds Hold

Let x be the input difference between the two values at a level, F the row value given the next pair (0,x), and D the difference of those row values. The reported pair at t adds a common offset to `F(x[t+1])`. Its difference is therefore `D[t](x[t+1])` even if this differs from the guess `x[t]`. Define `r[j] = x[j] − D[j](x[j+1])`, with zero terminal residual. The readout at t is the Bellman map applied to its next reported pair with `r[t+1]` added to the second entry. The local discrepancy is bounded by the largest probability of that successor times the absolute residual. A Bellman step cannot increase the maximum absolute error. Summing these local bounds charges every residual at most once. Using the transition at j instead of j−1 would be wrong.

Keep the original error recurrence for the relative input. Let w bound an action gap error obtained from it. The [binary policy inverse](../curvature/policy.md) gives a probability error at most `w/[λ (∛p + ∛(1−p))³]`, capped at one. At a uniform prior this divides the previous uncapped bound by four. One scalar coefficient per distinct prior can be prepared. The time tree and its scan counts stay fixed. These real arithmetic tests do not include rounding bounds for the general solver.

The [policy audit](../../../../measurements/samples.md) (`returns.tsv`) takes each reported probability as a new policy on the original model. Apply the conditional transition and immediate reward under that policy from every state. Each extra backward evaluation takes H paired steps, 8,440,576 in total. It supplies no information to the solver. The audit also sums the per-layer maximum of `|π̂₁−π₁| |Q₁−Q₀|` across states using the reference scores. This bounds the absolute return difference by induction. Only this diagnostic and similar consistency checks use the absolute allowance of 10⁻⁹. The qualification thresholds on bounds have no such slack. An error in executable return can exceed the error in a reported raw value. Conversely, the raw payoff of the approximate policy can exceed that of a policy selected under a penalty.

## Reproduce

The [three runs](records.sha256) include the first x86-64 screen and the new comparison on AArch64 and x86-64. The latter two use `CPython 3.14.4` and `3.11.18` respectively. All four tables are byte identical. In the detailed rows only the probability bound differs in 1,024 entries, by at most four binary64 spacings and at most `2⁻⁵¹` in absolute value. This comparison changes interpreter and architecture together.

Run from the repository root with Python 3.11 or newer. The tests and integer check need no data. The complete calculation takes several minutes on a single CPU.

```sh
d=crates/bench/compare/compute/parallel/brackets
python3 -BS -m unittest discover -s "$d"
python3 -BS "$d/switch.py"
python3 -BS "$d/tables.py" --check
```

To write the full comparison, give `tables.py` the option `--out` with a new directory under `archives/lab/` in place of `--check`. To check saved data without repeating the solves use `scripts/test/compute brackets` with the [measurement archive](../../../../measurements/README.md). Its [independent reader](review.py) reconstructs the schedules, work, accuracy gates, and table entries. It takes numerical errors from the saved rows. The [integer check](switch.md) recomputes the specific Switch cases independently. The source inventory includes the original protocols and code. A study checkout can reproduce the analysis even without the saved data.
