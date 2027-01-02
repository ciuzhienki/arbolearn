# A Scalar Backup from Four Lists

The [Rust kernel](kernel.rs) implements the [anchor](../../gradients/bounded/proof.md) and its [paired and cyclic conditional means](../../gradients/orbits/README.md). Use four original nonempty lists. The caller validates positive integer priors and a common multiplier interval with `0 < low < high`. It passes the full prior sum in `total` and packs the three arrays in the same order over just the paid actions. Each list indexes these arrays. Keep every occurrence, including the last ticket. The scalar uses scores in `[-1,1]`. Sampling actions still uses the original lists and acceptance draws.

## Grouping Cuts

The pilot contains every label seen outside the held window. Its complement among paid labels determines the backup, since all tickets of every missing label belong to the window. Moving a cut changes this set only at a first occurrence.

For a pair of length `t`, give each prefix and suffix of length `1..t−1` weight `1/(t−1)`. For a circle of length `N`, sweep the complementary pilot of length `k` from 3 to `N−1`. For each fixed length the pilot starts and the held starts correspond one to one. Its weight at every start is proportional to `C(k−1,2)`. The sum over `a ≤ k < b` is `C(b−1,3) − C(a−1,3)`. The kernel factors this difference and cancels a common factor of six when normalizing. Moving the start backwards brings just the incoming label to the front of the list of first occurrences. This costs `O(Nd)` for `d` paid labels before merging masks and evaluating backups.

For up to 64 labels the kernel merges equal masks in blocks of at most 4,096 entries. Larger menus use as many words as needed and evaluate each interval directly. These paths keep all weights. Their costs can differ considerably on long packets.

## Integrating Ticket Order

Imagine independent release trials on all exclusive tickets. A ticket with retention probability `r` releases with probability `t = 1−r` and has the anchor mixture score `v`. The first release in a uniform permutation is uniform among successful tickets. If none succeeds, the last ticket is uniform over all tickets.

Let `P[k]` denote the probability of exactly `k` successes. Let `A[k]` denote the expectation of the sum of successful scores times the indicator of this event. Start with `P[0] = 1` and zeros elsewhere. For each ticket, condition on its own release.

```text
P′[k] = r P[k] + t P[k−1]
A′[k] = r A[k] + t (A[k−1] + v P[k−1])
```

Indices below zero contribute zero. The answer is `P[0] mean(v) + sum_{k≥1} A[k]/k`. The same recurrence at unit score gives the floating mass for normalization. Equal multipliers make the selected ticket uniform by symmetry. Otherwise the recurrence takes quadratic time and linear space in the number of exclusive tickets. This integrates the same order law as the Python subset calculation. Floating evaluation can differ in the last bits.

## Offline Verification

The [Rust checks](check.rs) cover repeated labels, masks crossing word boundaries and a periodic packet spanning two cache blocks. The [Python test](test_cuts.py) compares all three scalar estimates with independent probability vectors on 138 synthetic packets. Use a Rust compiler supporting edition 2024 and Python 3.11 or later from the repository root.

```sh
c=crates/bench/compare/compute/parallel/conditioning/cuts
mkdir -p archives/lab
w=$(mktemp -d archives/lab/cuts.XXXXXXXX)
rustc --edition=2024 --test -Dwarnings -O "$c/check.rs" -o "$w/check"
"$w/check" --test-threads=1
python3 -BS "$c/test_cuts.py"
rm -- "$w/check"
rmdir -- "$w"
```
