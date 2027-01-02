# Tracking under Noisy Values

These runs diagnose why the defaults of the library play fewer optimal moves than PUCT under random playouts in the comparison with other libraries, as described in [the comparison protocol](../../docs/paired-benchmarks.md) and `scripts/bench/compare`. The positions are the 1000 Othello endgames with 14 empty squares of seed 2026 that `crates/bench/compare` generates, and every search is sequential halving with zero noise, bounds on, and one visit per step. The probes are the ignored tests of `crates/bench/compare/src/probe.rs`, run with `PROBE_DIR=crates/bench/compare/out cargo test --release <name> -- --ignored --nocapture` in `crates/bench/compare`, against the snapshot 97f5a51.

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## Settings Ruled Out

- Regression: The endgame experiment of the second stage, rerun on its own 400 positions (`stage_two_reproduces`), gave 67.2, 70.8, and 76.8 % at 64, 256, and 1024 visits, against the recorded 67.2, 71.2, and 77.0 %.
- Gumbel draws and bounds (`noise_and_bounds`): With one playout, the four combinations gave 62.5 to 68.9 % at 256 visits and 60.7 to 64.1 % at 1024; neither explains the plateau.
- Noise of the values (`four_playouts`, `puct_playouts`): With four playouts per leaf the defaults rose from 64.1 to 77.9 % at 1024 visits and PUCT from 82.7 to 87.3 %, so the gap halved.

## Mechanism

The ignored test `sigma_sweep` varied `c_scale` with `c_visit` 50 and recorded the plies of the playouts, which fall as the leaves deepen, and the entropy of the improved policy at the root. It is a diagnosis, not a tuning; the constants stay.

| `c_scale` | 256 Visits | 1024 Visits | Plies per Playout at 1024 | Root Entropy at 1024 | Hit Only at 256, Only at 1024 |
|---|---|---|---|---|---|
| 0.1, the default | 67.5 % | 64.1 % | 7.6 | 0.38 | 145, 111 |
| 0.03 | 77.0 % | 82.3 % | 12.1 | 0.48 | 46, 99 |
| 0.01 | 76.3 % | 81.8 % | 12.8 | 1.54 | 45, 100 |
| 0.003 | 74.9 % | 81.7 % | 12.8 | 2.09 | 33, 101 |

At the default, more search played worse on these positions: a sign test on the 256 discordant positions gives p of about 0.04, which a fresh seed must confirm because these positions were seen before. Softer transforms rise with the budget, keep the leaves shallower and the root broader, and reach the 82.7 % of PUCT. The transform `(c_visit + max N) * c_scale * q` acts on values that each node rescales to the interval from 0 to 1, which stretches differences that are pure noise to the whole interval, and its factor grows with the visits; on single playouts the target sharpens on luck and the search digs one narrow line.

Under the sharp static evaluator of the endgame experiments (`sharp_sweep`), the softer transform costs points instead: `c_scale` 0.1 against 0.03 played 81.3 against 78.8 % at 256 visits, with 63 positions hit only by 0.1 and 38 only by 0.03 (p about 0.01), and 82.9 against 81.0 % at 1024, with 69 and 50 (p about 0.08). No single constant serves both evaluators, so the strength of the transform should follow the noise of the values; the [open question](../../docs/open-questions.md#tracking-under-noisy-values) states the candidate and the rule that decides it.

## Decision

The candidate of the open question, `Transform::Standardized`, ran against the default on `endgames(1000, 14, 3)`, generated after the rule was written, with the library at the working tree of 13 December 2026 and the ignored test `pre_registered_rule`. The [current probe](../../crates/bench/compare/src/probe/sharp.rs) sets `Spill::Lateral` explicitly. Replay it from the project root with `cargo test --release --locked --manifest-path crates/bench/compare/Cargo.toml pre_registered_rule -- --ignored --nocapture`.

| Evaluator | Visits | Default | Candidate | Hit Only by the Default | Hit Only by the Candidate | Sign Test |
|---|---|---|---|---|---|---|
| One playout | 256 | 70.0 % | 77.2 % | 80 | 152 | p < 0.0001 |
| One playout | 1024 | 65.2 % | 82.0 % | 63 | 231 | p < 0.0001 |
| Sharp static | 256 | 82.2 % | 82.5 % | 37 | 40 | p = 0.82 |
| Sharp static | 1024 | 84.6 % | 83.6 % | 58 | 48 | p = 0.38 |

With one playout the candidate beats the default at 1024 visits and rises with the budget, hitting 112 positions only at 1024 against 64 only at 256; with the sharp evaluator it stays within 1.0 point of the default. Both conditions of the rule pass, so the transform becomes an option of the library, and the default waits for the strength tests with a network. On these fresh positions the default again played worse at 1024 visits than at 256, now beyond chance: 134 positions hit only at 256 against 86 only at 1024, p = 0.0015 by the sign test.

A subsequent review found three faults that these positions cannot show. All three were fixed before further experiments. In the original version, games that alternate decisions and chance nodes gave no sample of the noise, since the parent of every evaluated node was a chance node, which left the factor at zero; before any sample the factor was zero although the values then come from terminals and exact children, which carry no noise; and the value that untouched prior mass takes when no edge lacks a value stayed at 0, which values that no node rescales can lie below. Samples now compare with the nearest decision node above, the factor takes its floor before any sample, and that value is the lowest of the node. A rerun of `pre_registered_rule` with the fixes gave the same numbers as the table above. The match of arm D in Go, in the strength tests, started on a build from before the fixes, which differs only on chance nodes, before the first sample, and in rounding.

## Replay with the Alpha Search

The historical table above records a development build. The current implementation uses the same position generator, search seeds, one visit per step, zero Gumbel noise, and lateral spill. It includes later search changes, including the [root solver changes](experiments-halving-proofs.md). The archived aggregate counts alone cannot attribute a difference to any one of those changes.

Run both [paired checks](../../crates/bench/compare/src/probe/sharp.rs) from the repository root. The first checks the original decision rule on seed 3. With one playout at 1,024 visits, the standardized transform must win the paired comparison with a two-sided sign test at 5%. It must also solve at least as many positions as it did at 256 visits. With the sharp evaluator, it can lose at most two percentage points to Gumbel at either budget. The second check reports two additional seeds without changing the rule.

```sh
cargo test --locked --release --manifest-path crates/bench/compare/Cargo.toml -- \
  --ignored --nocapture --test-threads=1 pre_registered_rule tracking_on_additional_positions
```

Each row covers 1,000 solved positions with 14 empty squares. The scores count optimal actions at 256 and 1,024 visits. The adjacent columns count losses and gains on the same positions when the budget increases. These diagnostics do not imply that positions sampled from different seeds are disjoint.

| Seed | Evaluator | Gumbel scores | Lost / gained | Standardized scores | Lost / gained |
|---:|---|---:|---:|---:|---:|
| 3 | One playout | 710 → 668 | 131 / 89 | 768 → 836 | 49 / 117 |
| 31309 | One playout | 696 → 650 | 141 / 95 | 767 → 812 | 61 / 106 |
| 31327 | One playout | 685 → 688 | 102 / 105 | 789 → 835 | 52 / 98 |
| 3 | Sharp static | 822 → 847 | 37 / 62 | 825 → 836 | 41 / 52 |
| 31309 | Sharp static | 811 → 827 | 35 / 51 | 805 → 832 | 26 / 53 |
| 31327 | Sharp static | 826 → 846 | 34 / 54 | 829 → 849 | 26 / 46 |

On seed 3 with one playout and 1,024 visits, only Gumbel succeeded on 56 positions and only the standardized rule succeeded on 224 (two-sided p < 0.0001). The sharp evaluator at this budget gave the largest deficit for the standardized rule, 11 positions. The original rule passed. Gumbel declined with budget on two of the three playout panels. The standardized rule improved in all six aggregate comparisons but lost on individual positions in every one.

A separate check compared all 24,000 chosen moves between the last pre-rename source snapshot and Arbolearn on x86-64 with Rust 1.101. The actions agreed exactly. That comparison isolates the rename from the earlier changes to the search. It does not reproduce the original December development build byte for byte.
