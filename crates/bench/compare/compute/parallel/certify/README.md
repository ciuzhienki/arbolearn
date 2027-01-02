# A Binary64 Audit in Two Scan Rounds

[The prototype](scan.rs) encloses four returns for a known finite two-state chain with two actions and unit discount. Supply the actual probability x of deploying action one. For a uniform 53-bit grid starting at zero and a strict comparison with threshold c, use `x = ceil(2⁵³c)/2⁵³`. J executes this law. V is the exact recursive raw payoff under the policy maximizing expected score less λ times reverse KL from the prior. W maximizes return without a penalty. Z evaluates one supporting plane of the raw map. These values share the terminal payoffs.

Call `audit(rows, terminal, out, width)` with chronological pairs of the chain model's Row and Decision types. Require positive horizon and block length, finite inputs, positive price λ, prior a in (0,1), probabilities in [0,1], and a binary greedy index. The algorithm accepts x equal to zero or one. Require binary64 rounding to nearest with ties to even, gradual underflow, correctly rounded fused operations, and no algebraic reordering. Signed zeros represent the same real number.

## Interpret the Result

Success returns an enclosure. Apply every required tolerance and flag. An error or failed bound can leave a correct result unproved. Use an independent check in that case, such as the [serial certificate](../horizons/verify.md) for interior deployment probabilities.

- Each state receives intervals for J, Z, V, W, signed V−J, W−J, and the true action-one score advantage under V. A negative signed interval means the deployed policy earns more than the recursive one. The best raw return W can still be higher.
- `value`, `execution`, and `gap` bound the largest absolute differences between reported and recursive values, between V and J, and between reported and true gaps. State records include the value and gap error bounds.
- `uncertain` counts decisions where the saved gap and action lack a matching strict sign proof. Equal rewards and identical transitions permit an exact zero with action zero. The `probability` flag covers x and its exact complement within 1/100000 of the recursive probabilities. A separately rounded complement needs its own check. Both flags also appear per state.

## First Round

Let U be the reported value and set U at termination to the known payoff. For the action score vector `Q(Y) = r + P Y′`, define

```text
β = a(1−a)               D = β + (x−a)²
μ = (1−a)x²/D            Ω = λ(x−a)²/D
J = (1−x)Q₀(J) + xQ₁(J)
Z = (1−μ)Q₀(Z) + μQ₁(Z) − Ω.
```

Scan both stochastic affine recursions after subtracting U. Each immediate action reward becomes `r + P(U′−U)`, subtracting U inside the average. Terminal differences are zero. Compute any continuation gap using the difference of the U entries plus the difference of their corrections. This keeps a large common offset out of the error calculation.

For a row evaluated at Q(Z), put `g = Q₁−Q₀`. The larger eigenvalue of the symmetric matrix with diagonal `Q₀−λa, Q₁−λ(1−a)` and coupling λ√β is the raw recursive row value. This follows by substituting the binary posterior equation `g y(1−y) = λ(y−a)`. Rotate to the unit vector `(√a × (1−x), √(1−a) × x)/√D` and its quarter turn. The diagonal becomes Z and Z−A, and the coupling is √β C, where

```text
A = (2μ−1)g + λ − 2Ω
C = [x(1−x)g − λ(x−a)] / D.
```

The local excess over Z is `b = h + t` where `h = max(0,−A)` and `t(t+|A|) = βC²` with t nonnegative. Scale g and λ by dividing both by the larger of λ and the largest absolute gap endpoint. Restore the scale after bounding b.

Start with zero and an upper bound on `min(|C|/2, max Q − Z − h)`. This uses β ≤ 1/4 and the fact that the raw value averages scores. For `w = βC²`, update the lower bound on t using the lower w divided by an upper bound on `|A| + t`. Use that lower bound and the upper w to tighten the upper endpoint when the denominator is provably positive. Keep the original cap if the lower denominator endpoint reaches zero, including by underflow. Repeat the lower update. No posterior solve or square root is needed.

## Second Round

V−Z obeys an affine recursion with immediate b and an unknown mixture of the action transitions. Increasing a diagonal entry cannot decrease the largest eigenvalue, and a common shift translates it. The raw value change therefore lies between the two score changes. This proves existence of the mixture. For W−J the same proof uses the maximum and immediate error `max(−x g, (1−x)g)` at Q(J). Scan these two enclosures from zero.

Store two intervals per row of a block, for accumulated reward and the probability p of leaving in state one. To compose with a later block, blend each of its columns as `(1−p)u + p v`. Select both lower endpoints and the minimizing p endpoint for the lower bound. Reverse for the upper bound. Add the earlier reward interval to the reward column. This preserves the unit row sum and handles negative differences of transition probabilities. Enclosure follows by induction on the fixed tree. Regrouping can change tightness by losing correlation between columns. Fix and record the block length and tree before comparing results.

[Arithmetic](bound.rs) moves each rounded endpoint one representable step outward. Use exact identities for zeros, unit factors, negation, and identical blend endpoints. Compute the blend at each chosen corner using two fused multiply-adds, bounding the first by the segment between zero and u and the final result by the segment between u and v. Intersect only with known exact ranges. Reject invalid or unbounded intervals and any unproved positive D.

Form the true gap interval using Q(V). Compare its endpoints with `λ(y−a)/(y(1−y))` at points just inside the probability tolerance, multiplying through by the positive denominator. This inverse is increasing. A point outside the open support gives the corresponding inequality automatically. Rounding inward can reject a probability just inside the limit. The rational [reference](scan.py) accepts a proved tie for action zero. Rust requires structural equality at a tie.

## Cost and Limits

For H layers, length L, and M blocks, each round has `H−M` local merges, `2(M−1)` tree merges, and H suffix merges on paired maps. Its dependency depth is at most `2L−1 + 2 ceil(log₂ M)` merges. Add local arithmetic and the final balanced reduction. A merge uses eight interval blends with up to 32 fused operations. Some CPUs execute these in software. Two paired-map arrays each use 128 bytes per layer on this target. Also charge tree storage, setup, and both state reports. The prototype executes serially. A runtime advantage remains untested.

The [hand checks](test_scan.rs) include a common offset of `2⁶⁰`. At that scale the absolute V interval spans at least 128 while the four-step execution error bound stays below `10⁻¹²`. Poor centers can lose this advantage. In a two-step zero-reward chain, opposite reported values of magnitude `10¹²⁰` inflate the execution bound above `10¹⁰⁰`. A smallest subnormal prior can also prevent proof of a positive denominator.

Even exact reports can have loose bounds.

- With zero rewards and terminal values, let the final state-one row use a = 10⁻¹² and x = 0.000009. Elsewhere a = x = 1/2. Set λ = 1 and let each earlier action choose its corresponding state. The final probability error passes. One step earlier the V interval covers [−0.28, 0.68]. Another step back the probability test fails.
- Suppose action zero pays ten now. Action one pays zero and leads to an opportunity worth one next period. Executing zero throughout earns the hard optimum ten. The unknown mixture still permits both transitions, so the loss interval includes both zero and one.

The [independent checks](check.py) cover 36 rational chains, 52 single-step returns by exact squaring, 45 interval operations by rational corners, and five arithmetic rejections. For the exact-policy chain fixtures, the J, Z, V, V−J, and gap widths must stay below `10⁻¹⁰ λ`. This is a regression check on those inputs. Run from the repository root.

```sh
d=crates/bench/compare/compute/parallel/certify
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/certify.XXXXXXXX")
rustc --edition=2024 -Dwarnings -O --test "$d/test_scan.rs" -o "$w/tests"
"$w/tests" --test-threads=1 checks::
rustc --edition=2024 -Dwarnings -O "$d/probe.rs" -o "$w/probe"
python3 -BS "$d/check.py" "$w/probe"
```
