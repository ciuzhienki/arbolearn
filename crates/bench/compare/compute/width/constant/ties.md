# Two Constructed Tie Checks

Run [the same driver](ties.rs) against the two production libraries used for the block comparison. Set `d` to the study directory and `out` to the directory holding the libraries. No archived games or training are needed.

```sh
set -eu
for role in control proposal; do
  rustc --edition=2024 -O -Ccodegen-units=1 -Cstrip=symbols \
    --extern "arbolearn=$out/lib$role.rlib" "$d/ties.rs" -o "$out/ties-$role"
  "$out/ties-$role" "$role"
done
```

Use the default standardized transform, tracking, and halving. Compare the same small trees with base c equal to 0.25 and 0.30. In real arithmetic this shift of the mover's estimates and payoffs leaves all action gaps unchanged.

**Interior allocation.** Draw root noise for each seed from 0 through 1,023. Use equal priors, 16 visits, packets of one, reward zero, and discount one. Both root actions get eight visits. The root estimate is c + 1/8. Action one pays c + 1/128. Action zero leads to a decision with two options. Its first option opens three leaves paying c, c, and c + 1/8. Its second pays c. Both internal estimates are c.

The reference split the seven internal visits 4 and 3 at 0.25, then 3 and 4 at 0.30 on all seeds. The last leaf became unreachable within budget. Paired root actions in order 00, 01, 10, 11 had counts 437, 180, 0, 407. The repair kept the first allocation and gave 617, 0, 0, 407. In both versions, 407 draws chose the inferior root action at both levels.

**Shared paths.** Use four uniform root choices, 32 visits, zero noise and packet widths 2, 3, and 4. The last two choices pay c. The first two reach the same decision with prior weights 6 and 1. The favored edge pays c to the mover and either +1 or −1 to the other player. Both returns can be path terminals. In the mixed case the positive one comes from an ordinary child. The alternative pays c + 1/8 to the mover and zero to the other player.

Each printed triple gives the final action, the favored edge's first coordinate at the 16-visit cut, and the alternative's visits there. Across all six comparisons the unmodified control switched from 0 to 2, losing 1/8 under optimal continuation. The three returns on the favored edge rounded one step below 0.30. The repair kept action 0 and the exact coordinate. With width four it also reached the better edge before the cut. Both changes to the library are present together, so this comparison cannot separate their contributions.

The role arguments enforce the counts recorded on Linux x86-64 with Rust 1.101.0. Root draws and close comparisons may vary across math libraries and architectures. Use `report` instead of a role to print counts with structural checks only. This mode does not certify the reference counts. These are repeated draws on one tree and six settings of a constructed graph. They do not estimate prevalence across tasks.
