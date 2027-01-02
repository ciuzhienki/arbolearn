# Algorithm checks on ARM64

Rust release build on the ARM64 CPU. The standard test run precedes the focused run below. The focused run also includes the two opt-in experiments. From the workspace root, reproduce it with

```sh
cargo test --release --lib -- --include-ignored --nocapture --test-threads=1 gumbel_separation halving_certificates halving_can_reverse reverse_kl regularized_target sparse_regularized sampled::_tests::_generated indexed_moves_are_generated experiment_algorithms history_tree searches_converge_to_the_exact_value weighted_lotteries chance_values_become_exact exp3_ix_matches experiment_joint_gap simultaneous_choices_use_only
```

[Interpretation and limits](../../docs/design-evidence.md#algorithm-catalogue-checks) accompany the raw output.

The [endgame comparison](../../src/search/_experiments/_design.rs) uses 1,600 distinct ten-empty Othello positions for win/draw/loss (seed 12601) and 1,200 distinct nine-empty positions for disc margin (seed 12602). Each variant uses sequential halving with a cap of 16, no root noise and packets of one. The printed `m` is the hypothetical budget-derived cap. No position exceeds either cap. `sharp=false` uses one random rollout per evaluation and `sharp=true` uses the static evaluator. The first integer on each variant line counts optimal choices. Losses and gains are paired against Control, with a two-sided sign test, an unadjusted percentage-point difference and approximate 95% interval. Regrets are for the played action, visit distribution and improved policy, in that order. These comparisons are exploratory.

```text
running 277 tests
................................ii....................................i................ 87/277
.............ii.iiiiiii............i.........ii....iiii.i.iii.iii...................... 174/277
........................................................i.............................i 261/277
iiii............
test result: ok. 245 passed; 0 failed; 32 ignored; 0 measured; 0 filtered out; finished in 2.36s


running 19 tests
test alloc::_regularized::tests::regularized_target_is_affine_invariant_and_respects_ties ... ok
test alloc::_regularized::tests::reverse_kl_has_unit_mass_and_equal_marginals ... ok
test sampled::_bandit::tests::exp3_ix_matches_dense_probabilities_on_every_draw ... dense EXP3-IX checks=16384 max step=1.1102230246251565e-15 replay=1.5274004283583054e-11
ok
test sampled::_tests::_generated::continuous_recommendation_tracks_the_known_optimum ... continuous n=64 mean loss=0.062731
continuous n=1024 mean loss=0.015895
continuous n=4096 mean loss=0.008595
ok
test sampled::_tests::_generated::proposals_widen_without_enumeration_and_replay_exactly ... ok
test sampled::_tests::_joint::experiment_joint_gap ... visits=64 mean=0.41169 worst=0.75236 worse=0
visits=256 mean=0.29424 worst=0.47656 worse=13
visits=1024 mean=0.17592 worst=0.27720 worse=4
visits=4096 mean=0.09399 worst=0.15144 worse=0
visits=16384 mean=0.04781 worst=0.06973 worse=1
ok
test sampled::_tests::_joint::simultaneous_choices_use_only_each_players_private_history ... ok
test sampled::_tests::indexed_moves_are_generated_once_even_with_chance_and_full_width ... ok
test search::_chance::_tests::chance_values_become_exact_once_every_outcome_is_visited ... ok
test search::_chance::_tests::weighted_lotteries_match_integer_packets_and_expectations ... chance packets and expectations=1024
ok
test search::_experiments::_bandits::halving_certificates_match_full_search ... 1208/2016 early, 45714/69696 visits saved
ok
test search::_experiments::_bandits::sparse_regularized_packets_follow_the_reported_dense_target ... reverse KL packets=252
ok
test search::_experiments::_design::experiment_algorithms ... score=false sharp=false budget=64 n=1600 m=16 affected=0
Control 1188 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=64.49 regret=0.4275/0.7925/0.5082
RangeRegularized 1192 -110 +114 p=8.41188e-1 delta=+0.25±1.83 evals=64.39 regret=0.4275/0.7879/0.5226
Gumbel 1133 -168 +113 p=1.23596e-3 delta=-3.44±2.05 evals=63.38 regret=0.4894/0.7895/0.5354
Puct 1193 -115 +120 p=7.94212e-1 delta=+0.31±1.88 evals=64.29 regret=0.4263/0.7879/0.5045
score=false sharp=false budget=256 n=1600 m=42 affected=0
Control 1348 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=243.54 regret=0.2487/0.7169/0.2969
RangeRegularized 1331 -143 +126 p=3.29302e-1 delta=-1.06±2.01 evals=244.96 regret=0.2762/0.7047/0.3467
Gumbel 1168 -287 +107 p=4.15947e-20 delta=-11.25±2.37 evals=191.74 regret=0.4494/0.7285/0.4658
Puct 1369 -96 +117 p=1.70423e-1 delta=+1.31±1.79 evals=245.49 regret=0.2294/0.7027/0.2706
score=false sharp=true budget=64 n=1600 m=16 affected=0
Control 1256 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=61.98 regret=0.3488/0.6705/0.3827
RangeRegularized 1276 -26 +46 p=2.44609e-2 delta=+1.25±1.04 evals=61.08 regret=0.3287/0.6660/0.4214
Gumbel 1266 -45 +55 p=3.68202e-1 delta=+0.62±1.23 evals=60.21 regret=0.3387/0.6663/0.3927
Puct 1242 -40 +26 p=1.08857e-1 delta=-0.88±0.99 evals=61.08 regret=0.3625/0.6700/0.3880
score=false sharp=true budget=256 n=1600 m=42 affected=0
Control 1307 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=222.55 regret=0.2950/0.6766/0.3057
RangeRegularized 1333 -31 +57 p=7.34341e-3 delta=+1.62±1.15 evals=218.28 regret=0.2700/0.6657/0.3237
Gumbel 1339 -36 +68 p=2.20943e-3 delta=+2.00±1.25 evals=201.87 regret=0.2619/0.6645/0.2793
Puct 1291 -53 +37 p=1.13344e-1 delta=-1.00±1.16 evals=223.47 regret=0.3113/0.6752/0.3251
score=true sharp=false budget=256 n=1200 m=42 affected=0
Control 816 -0 +0 p=1.00000e0 delta=+0.00±0.00 evals=215.04 regret=2.1600/7.9379/2.3726
RangeRegularized 822 -135 +141 p=7.63505e-1 delta=+0.50±2.71 evals=223.11 regret=2.0608/7.9903/3.0143
Gumbel 713 -242 +139 p=1.46827e-7 delta=-8.58±3.15 evals=132.83 regret=3.4500/8.1691/3.6285
ok
test search::_paths::searches_converge_to_the_exact_value_under_both_rules ... ok
test search::_solving::history_tree_filters_chance_before_proving_discounted_returns ... ok
test search::_solving::history_tree_separates_equal_boards_at_the_third_occurrence ... ok
test search::_solving::history_trees_keep_proofs_on_their_own_paths ... history bounds checked=320
ok
test search::_stop_tests::gumbel_separation_covers_unresolved_rivals ... unresolved cases=576 early=206 saved evaluations=3785
ok
test search::_stop_tests::halving_can_reverse_a_decision_without_changing_either_value ... ok

test result: ok. 19 passed; 0 failed; 0 ignored; 0 measured; 258 filtered out; finished in 7.07s
```
