# Experimental Datasets

Use a dataset ID with the [measurement tools](README.md). The [catalog](../../../data/catalog.json) lists the original paths, sizes, digests, and commands. The sizes below count the records before packing. Datasets are listed by package and topic, in the order that the packages hold them.

## `execution/benchmarks`

### `engines`

10 records, 565,100 bytes. Read the [study notes](../../../docs/performance/rust-jax.md).

### `partition`

66 records, 10,435,221 bytes. Read the [study notes](../compare/partition/README.md).

## `execution/burn`

### `burn-a16-control`

1 record, 2,691 bytes. Read the [study notes](../../../docs/performance/burn/profiling/a16-static/README.md).

### `burn-a16-gradient-roots`

6 records, 114,199 bytes. Read the [study notes](../compare/cubecl/gradient-roots/README.md).

### `burn-a16-live-adam`

1 record, 7,796 bytes. Read the [study notes](../compare/cubecl/live-adam/README.md).

### `burn-a16-live-groups`

5 records, 135,056 bytes. Read the [study notes](../compare/cubecl/optimizer-state/live/README.md).

### `burn-a16-live-layouts`

9 records, 269,987 bytes. Read the [study notes](../compare/cubecl/optimizer-state/live/layouts/README.md).

### `burn-a16-live-published`

4 records, 223,174 bytes. Read the [study notes](../../../docs/performance/burn/profiling/a16-live-groups/published/README.md).

### `burn-a16-loader`

2 records, 16,336 bytes. Read the [study notes](../../../docs/performance/burn/profiling/a16-loader/README.md).

### `burn-a16-pool`

2 records, 52,558 bytes. Read the [study notes](../../../docs/performance/burn/profiling/a16-pool/README.md).

### `burn-a16-prediction-prefix`

6 records, 41,522 bytes. Read the [study notes](../compare/cubecl/prediction-prefix/README.md).

### `burn-a16-workspace`

2 records, 91,411 bytes. Read the [study notes](../compare/cubecl/workspace/README.md).

### `burn-continuous`

7 records, 66,426 bytes. Read the [study notes](../../../docs/performance/burn/updates/continuous/README.md).

### `burn-continuous-residual`

6 records, 157,416 bytes. Read the [study notes](../../../docs/performance/burn/updates/continuous/residual/README.md).

### `burn-continuous-student`

6 records, 243,603 bytes. Read the [study notes](../../../docs/performance/burn/updates/continuous/student/README.md).

### `burn-control`

6 records, 1,296,727 bytes. Read the [study notes](../../../docs/performance/burn.md).

### `burn-cpu-ablation`

4 records, 40,109 bytes. Read the [study notes](../../../docs/performance/burn/cpu/ablation.md).

### `burn-cpu-autodiff`

5 records, 123,772 bytes. Read the [study notes](../../../docs/performance/burn/cpu/autodiff.md).

### `burn-cpu-isolated`

3 records, 154,915 bytes. Read the [study notes](../../../docs/performance/burn/cpu/isolated/conditions/README.md).

### `burn-cpu-ownership`

5 records, 218,852 bytes. Read the [study notes](../../../docs/performance/burn/cpu/fork.md).

### `burn-cpu-schedules`

2 records, 185,879 bytes. Read the [study notes](../../../docs/performance/burn/cpu/combined.md).

### `burn-cpu-stability`

8 records, 819,652 bytes. Read the [study notes](../../../docs/performance/burn/cpu/stability/README.md).

### `burn-cpu-tables`

2 records, 33,582 bytes. Read the [study notes](../../../docs/performance/burn/cpu/tables/README.md).

### `burn-cuda-updates`

8 records, 90,019 bytes. Read the [study notes](../../../docs/performance/burn/updates/README.md).

### `burn-precision`

4 records, 317,512 bytes. Read the [study notes](../../../docs/performance/burn/precision.md).

### `burn-profiling`

6 records, 199,588 bytes. Read the [study notes](../../../docs/performance/burn.md).

### `training-turing`

102 records, 9,642,147 bytes. Read the [study notes](../compare/training/turing/study/development.md).

## `execution/cubecl`

### `cubecl-activation`

2 records, 4,659 bytes. Read the [study notes](../compare/cubecl/activation/README.md).

### `cubecl-optimizer`

6 records, 315,942 bytes. Read the [study notes](../compare/cubecl/optimizer-state/published/labelled/timing/README.md).

## `execution/models`

### `computation`

17 records, 404,344 bytes. Read the [study notes](../../../docs/design/computation.md).

### `othello`

6 records, 726,733 bytes. Read the [study notes](../../../docs/paired-benchmarks.md).

## `execution/parallel`

### `compute-affinity`

73 records, 9,662,506 bytes. Read the [study notes](../compare/compute/parallel/affinity/README.md).

### `compute-amortized`

7 records, 200,795 bytes. Read the [study notes](../compare/compute/parallel/amortized/README.md).

### `compute-arena`

8 records, 3,017,646 bytes. Read the [study notes](../compare/compute/parallel/arena/README.md).

### `compute-batches`

3 records, 1,393,088 bytes. Read the [study notes](../compare/compute/parallel/batches/README.md).

### `compute-bitwise`

2 records, 714,552 bytes. Read the [study notes](../compare/compute/parallel/bitwise/README.md).

### `compute-blocks`

3 records, 13,306,002 bytes. Read the [study notes](../compare/compute/parallel/blocks/README.md).

### `compute-boards`

4 records, 4,885,289 bytes. Read the [study notes](../compare/compute/parallel/boards/README.md).

### `compute-brackets`

3 records, 5,080,884 bytes. Read the [study notes](../compare/compute/parallel/brackets/README.md).

### `compute-centering`

4 records, 3,672,462 bytes. Read the [study notes](../compare/compute/parallel/centering/README.md).

### `compute-changes`

9 records, 311,091 bytes. Read the [study notes](../compare/compute/parallel/changes/README.md).

### `compute-coalesce`

4 records, 957,931 bytes. Read the [study notes](../compare/compute/parallel/coalesce/README.md).

### `compute-compact`

17 records, 156,491 bytes. Read the [study notes](../compare/compute/parallel/compact/README.md).

### `compute-conditioning`

21 records, 23,085,868 bytes. Read the [study notes](../compare/compute/parallel/conditioning/README.md).

### `compute-crossover`

35 records, 482,906 bytes. Read the [study notes](../compare/compute/parallel/crossover/README.md).

### `compute-discoveries`

6 records, 328,344 bytes. Read the [study notes](../compare/compute/parallel/discoveries/README.md).

### `compute-distill`

9 records, 570,179 bytes. Read the [study notes](../compare/compute/parallel/distill/README.md).

### `compute-endplay`

51 records, 5,195,546 bytes. Read the [study notes](../compare/compute/parallel/endplay/README.md).

### `compute-endpoints`

4 records, 1,976,131 bytes. Read the [study notes](../compare/compute/parallel/endpoints/README.md).

### `compute-forecast`

5 records, 9,262,737 bytes. Read the [study notes](../compare/compute/parallel/forecast/README.md).

### `compute-fronts`

5 records, 1,939,153 bytes. Read the [study notes](../compare/compute/parallel/fronts/README.md).

### `compute-gapnet`

5 records, 799,751 bytes. Read the [study notes](../compare/compute/parallel/gapnet/README.md).

### `compute-gradients`

46 records, 123,765,752 bytes. Read the [study notes](../compare/compute/parallel/gradients/README.md).

### `compute-horizons`

8 records, 136,005,828 bytes. Read the [study notes](../compare/compute/parallel/horizons/README.md).

### `compute-hostgraph`

27 records, 4,367,353 bytes. Read the [study notes](../compare/compute/parallel/hostgraph/README.md).

### `compute-incumbent`

2 records, 72,706 bytes. Read the [study notes](../compare/compute/parallel/incumbent/README.md).

### `compute-labels`

1 record, 194,678 bytes. Read the [study notes](../compare/compute/parallel/labels/README.md).

### `compute-menus`

17 records, 160,552 bytes. Read the [study notes](../compare/compute/parallel/menus/README.md).

### `compute-neural`

5 records, 2,279,546 bytes. Read the [study notes](../compare/compute/parallel/neural/README.md).

### `compute-overlap`

6 records, 3,937,766 bytes. Read the [study notes](../compare/compute/parallel/overlap/README.md).

### `compute-portable`

17 records, 37,420 bytes. Read the [study notes](../compare/compute/parallel/portable/README.md).

### `compute-prefix`

20 records, 470,756 bytes. Read the [study notes](../compare/compute/parallel/prefix/README.md).

### `compute-pricing`

3 records, 1,851,649 bytes. Read the [study notes](../compare/compute/parallel/pricing/README.md).

### `compute-projection`

5 records, 6,035,192 bytes. Read the [study notes](../compare/compute/parallel/projection/README.md).

### `compute-propagation`

15 records, 978,817 bytes. Read the [study notes](../compare/compute/parallel/propagation/README.md).

### `compute-quadratic`

8 records, 4,277,441 bytes. Read the [study notes](../compare/compute/parallel/quadratic/README.md).

### `compute-rejoin`

4 records, 1,604,487 bytes. Read the [study notes](../compare/compute/parallel/rejoin/README.md).

### `compute-requests`

2 records, 1,306,291 bytes. Read the [study notes](../compare/compute/parallel/requests/README.md).

### `compute-resident`

49 records, 8,300,822 bytes. Read the [study notes](../compare/compute/parallel/resident/README.md).

### `compute-reuse`

3 records, 135,733 bytes. Read the [study notes](../compare/compute/parallel/reuse/README.md).

### `compute-routing`

1 record, 31,211,536 bytes. Read the [study notes](../compare/compute/parallel/routing/README.md).

### `compute-runs`

14 records, 1,919,395 bytes. Read the [study notes](../compare/compute/parallel/runs/README.md).

### `compute-scoped`

17 records, 155,850 bytes. Read the [study notes](../compare/compute/parallel/scoped/README.md).

### `compute-sessions`

68 records, 10,866,247 bytes. Read the [study notes](../compare/compute/parallel/sessions/README.md).

### `compute-spread`

33 records, 5,781,029 bytes. Read the [study notes](../compare/compute/parallel/spread/README.md).

### `compute-storage`

4 records, 8,885,244 bytes. Read the [study notes](../compare/compute/parallel/storage/README.md).

### `compute-tailbatch`

36 records, 27,040,970 bytes. Read the [study notes](../compare/compute/parallel/tailbatch/README.md).

### `compute-tracking`

3 records, 56,805 bytes. Read the [study notes](../compare/compute/parallel/tracking/README.md).

### `compute-transport`

63 records, 8,683,173 bytes. Read the [study notes](../compare/compute/parallel/transport/README.md).

### `compute-twisting`

7 records, 1,116,535 bytes. Read the [study notes](../compare/compute/parallel/twisting/README.md).

### `compute-warp`

3 records, 2,627,818 bytes. Read the [study notes](../compare/compute/parallel/warp/README.md).

### `compute-waves`

3 records, 1,605,456 bytes. Read the [study notes](../compare/compute/parallel/waves/README.md).

### `feedback-erase`

16 records, 233,144,513 bytes. Read the [study notes](../compare/compute/parallel/feedback/batch/erase/protocol.md).

### `feedback-learn`

519 records, 172,010,625 bytes. Read the [study notes](../compare/compute/parallel/feedback/batch/coupled/learn/precision-plan.md).

### `wavefront-isolation`

5 records, 132,047 bytes. Read the [study notes](../compare/compute/parallel/wavefront/isolation.md).

## `execution/regression`

### `regression-affine`

1 record, 20,858 bytes. Read the [study notes](../../../docs/performance/regression/affine.md).

### `regression-allocation`

9 records, 557,842 bytes. Read the [study notes](../../../docs/performance/regression/allocation/README.md).

### `regression-compact`

1 record, 7,947 bytes. Read the [study notes](../../../docs/performance/regression/compact/README.md).

### `regression-cpu-search`

4 records, 158,615 bytes. Read the [study notes](../../../docs/performance/regression/cpu-search/rounds.md).

### `regression-priors`

2 records, 163,356 bytes. Read the [study notes](../../../docs/performance/regression/prior-cost.md).

### `regression-retained`

1 record, 69,352 bytes. Read the [study notes](../../../docs/performance/regression/retained/README.md).

### `regression-roots`

3 records, 122,307 bytes. Read the [study notes](../../../docs/performance/regression/roots.md).

### `regression-sample-totals`

2 records, 28,745 bytes. Read the [study notes](../../../docs/performance/regression/sample-totals.md).

### `regression-tilt`

3 records, 40,023 bytes. Read the [study notes](../../../docs/performance/regression/tilt.md).

## `execution/stream`

### `compute-choice`

8 records, 22,780,954 bytes. Read the [study notes](../compare/compute/stream/choice/README.md).

### `compute-menu`

16 records, 77,010,259 bytes. Read the [study notes](../compare/compute/stream/menu/README.md).

### `compute-stream`

22 records, 156,545,102 bytes. Read the [study notes](../compare/compute/stream/README.md).

### `compute-support`

8 records, 21,758,454 bytes. Read the [study notes](../compare/compute/stream/support/README.md).

## `execution/system`

### `compute-average`

2 records, 5,651 bytes. Read the [study notes](../compare/compute/system/average/README.md).

### `compute-churn`

9 records, 205,779 bytes. Read the [study notes](../compare/compute/system/churn/README.md).

### `compute-deployment`

2 records, 36,464 bytes. Read the [study notes](../compare/compute/system/deployment/README.md).

### `compute-guarded`

20 records, 617,806 bytes. Read the [study notes](../compare/compute/system/guarded/README.md).

### `compute-margins`

8 records, 6,235,982 bytes. Read the [study notes](../compare/compute/system/margins/README.md).

### `compute-public`

4 records, 1,652 bytes. Read the [study notes](../compare/compute/system/public/README.md).

### `compute-repair`

8 records, 3,204,065 bytes. Read the [study notes](../compare/compute/system/repair/README.md).

### `compute-repeated`

3 records, 21,284 bytes. Read the [study notes](../compare/compute/system/repeated/README.md).

### `compute-repetition`

8 records, 46,347 bytes. Read the [study notes](../compare/compute/system/repetition/README.md).

### `compute-single`

4 records, 73,411 bytes. Read the [study notes](../compare/compute/system/single/README.md).

### `compute-system`

17 records, 397,789 bytes. Read the [study notes](../compare/compute/system/README.md).

### `compute-trace`

1 record, 299,556 bytes. Read the [study notes](../compare/compute/system/trace/README.md).

### `compute-window`

18 records, 345,220 bytes. Read the [study notes](../compare/compute/system/window/README.md).

## `learning/history`

### `compute-additive`

3 records, 96,205,062 bytes. Read the [study notes](../compare/compute/history/additive/README.md).

### `compute-backward`

8 records, 4,279,937 bytes. Read the [study notes](../compare/compute/history/backward/README.md).

### `compute-blend`

8 records, 122,353,682 bytes. Read the [study notes](../compare/compute/history/blend/README.md).

### `compute-booking`

17 records, 8,172,651 bytes. Read the [study notes](../compare/compute/history/booking/README.md).

### `compute-braking`

10 records, 2,290,880 bytes. Read the [study notes](../compare/compute/history/braking/README.md).

### `compute-challenge`

4 records, 369,080 bytes. Read the [study notes](../compare/compute/history/challenge/README.md).

### `compute-clip`

3 records, 1,752,446 bytes. Read the [study notes](../compare/compute/history/clip/README.md).

### `compute-coordinates`

8 records, 11,455,087 bytes. Read the [study notes](../compare/compute/history/coordinates/README.md).

### `compute-coverage`

10 records, 36,118,903 bytes. Read the [study notes](../compare/compute/history/coverage/README.md).

### `compute-deploy`

5 records, 9,175,458 bytes. Read the [study notes](../compare/compute/history/deploy/README.md).

### `compute-design`

2 records, 1,308,211 bytes. Read the [study notes](../compare/compute/history/design/README.md).

### `compute-duel`

3 records, 25,721,426 bytes. Read the [study notes](../compare/compute/history/duel/README.md).

### `compute-eligibility`

4 records, 17,473,435 bytes. Read the [study notes](../compare/compute/history/eligibility/README.md).

### `compute-first`

8 records, 7,724,611 bytes. Read the [study notes](../compare/compute/history/first/README.md).

### `compute-fit`

4 records, 1,558,469 bytes. Read the [study notes](../compare/compute/history/holding/fit/README.md).

### `compute-heads`

6 records, 5,858 bytes. Read the [study notes](../compare/compute/history/heads/README.md).

### `compute-history`

12 records, 187,902,311 bytes. Read the [study notes](../compare/compute/history/README.md).

### `compute-holdout`

6 records, 14,409,887 bytes. Read the [study notes](../compare/compute/history/holdout/README.md).

### `compute-instant`

6 records, 36,995,639 bytes. Read the [study notes](../compare/compute/history/instant/README.md).

### `compute-intake`

8 records, 13,458,457 bytes. Read the [study notes](../compare/compute/history/intake/README.md).

### `compute-interpolation`

3 records, 25,961,435 bytes. Read the [study notes](../compare/compute/history/interpolation/README.md).

### `compute-lag`

6 records, 21,087,009 bytes. Read the [study notes](../compare/compute/history/lag/README.md).

### `compute-lspi`

6 records, 2,212,139 bytes. Read the [study notes](../compare/compute/history/lspi/README.md).

### `compute-memory`

4 records, 830,705 bytes. Read the [study notes](../compare/compute/history/memory/README.md).

### `compute-minto`

9 records, 12,018,152 bytes. Read the [study notes](../compare/compute/history/minimum/README.md).

### `compute-missing`

6 records, 26,229,564 bytes. Read the [study notes](../compare/compute/history/missing/README.md).

### `compute-normalize`

3 records, 11,181,577 bytes. Read the [study notes](../compare/compute/history/normalize/README.md).

### `compute-phase`

10 records, 23,374,985 bytes. Read the [study notes](../compare/compute/history/phase/README.md).

### `compute-readout`

6 records, 25,004,540 bytes. Read the [study notes](../compare/compute/history/transfer/README.md).

### `compute-regions`

6 records, 101,166,756 bytes. Read the [study notes](../compare/compute/history/regions/README.md).

### `compute-residual`

4 records, 13,543,846 bytes. Read the [study notes](../compare/compute/history/residual/README.md).

### `compute-retarget`

10 records, 116,761,544 bytes. Read the [study notes](../compare/compute/history/retarget/README.md).

### `compute-retention`

10 records, 14,088,741 bytes. Read the [study notes](../compare/compute/history/retention/README.md).

### `compute-scale`

6 records, 59,859,038 bytes. Read the [study notes](../compare/compute/history/scale/README.md).

### `compute-shock`

9 records, 9,050,871 bytes. Read the [study notes](../compare/compute/history/shock/README.md).

### `compute-sites`

6 records, 37,889,684 bytes. Read the [study notes](../compare/compute/history/sites/README.md).

### `compute-slope`

10 records, 10,189,579 bytes. Read the [study notes](../compare/compute/history/slope/README.md).

### `compute-stitch`

8 records, 16,121,976 bytes. Read the [study notes](../compare/compute/history/stitch/README.md).

### `compute-tangent`

11 records, 17,066,905 bytes. Read the [study notes](../compare/compute/history/tangent/README.md).

### `compute-triangle`

3 records, 12,144,550 bytes. Read the [study notes](../compare/compute/history/triangle/README.md).

### `compute-twins`

10 records, 48,076,968 bytes. Read the [study notes](../compare/compute/history/twins/README.md).

## `learning/representation`

### `representation-aggregation`

12 records, 1,065,370 bytes. Read the [study notes](../compare/representation/aggregation/README.md).

### `representation-auxiliary`

16 records, 4,152,168 bytes. Read the [study notes](../compare/representation/auxiliary/README.md).

### `representation-classification`

3 records, 25,910 bytes. Read the [study notes](../compare/representation/classification/README.md).

### `representation-mountain`

4 records, 52,185 bytes. Read the [study notes](../compare/representation/mountain/README.md).

### `representation-tabular`

1 record, 5,126 bytes. Read the [study notes](../compare/representation/tabular/README.md).

## `learning/returns`

### `returns-classification`

2 records, 760,674 bytes. Read the [study notes](../../../docs/performance/returns/classification.md).

### `returns-coupling`

1 record, 166,689 bytes. Read the [study notes](../../../docs/performance/returns/coupling.md).

### `returns-covariance`

1 record, 2,269,995 bytes. Read the [study notes](../../../docs/performance/returns/covariance-protocol.md).

### `returns-lookup`

1 record, 15,646 bytes. Read the [study notes](../../../docs/performance/returns/search-plan/lookup/README.md).

### `returns-search-plan`

92 records, 5,688,127 bytes. Read the [study notes](../../../docs/performance/returns/search-plan/README.md).

## `learning/supervised`

### `supervised-alpha`

3 records, 266,732 bytes. Read the [study notes](../compare/training/supervised/alpha/README.md).

### `supervised-archive`

15 records, 985,252 bytes. Read the [study notes](../compare/training/supervised/archive/README.md).

### `supervised-controls`

5 records, 1,197,764 bytes. Read the [study notes](../compare/training/supervised/controls/README.md).

### `supervised-flex`

2 records, 313,572 bytes. Read the [study notes](../compare/training/supervised/flex/README.md).

### `supervised-profiling`

8 records, 95,507 bytes. Read the [study notes](../compare/training/supervised/profiling/README.md).

### `supervised-quality`

6 records, 341,169 bytes. Read the [study notes](../compare/training/supervised/quality/README.md).

### `supervised-squared`

1 record, 96,871 bytes. Read the [study notes](../compare/training/supervised/squared/README.md).

## `learning/values`

### `learning-replay`

12 records, 2,660,280 bytes. Read the [study notes](../compare/learning/replay/README.md).

### `q-decisions`

2 records, 25,391,548 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/README.md).

### `q-exchange`

2 records, 17,205,688 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/exchange/README.md).

### `q-learning`

3 records, 2,559,460 bytes. Read the [study notes](../compare/training/quality/README.md).

### `q-refresh`

3 records, 8,390,200 bytes. Read the [study notes](../compare/training/quality/refresh/README.md).

### `q-selection`

2 records, 16,644,160 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/selection/README.md).

### `q-single`

2 records, 20,399,980 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/selection/single/README.md).

### `q-size`

2 records, 20,396,600 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/selection/size/README.md).

### `q-system`

4 records, 48,395 bytes. Read the [study notes](../compare/training/quality/refresh/decisions/system/README.md).

## `search/budget`

### `budget-acquisition`

6 records, 775,340 bytes. Read the [study notes](../../../docs/performance/budget/acquisition/README.md).

### `budget-action-cross`

2 records, 1,236,790 bytes. Read the [study notes](../../../docs/performance/budget/action-cross-protocol.md).

### `budget-chance-cross`

2 records, 699,616 bytes. Read the [study notes](../../../docs/performance/budget/chance-cross/leaders-protocol.md).

### `budget-continuation`

2 records, 97,041 bytes. Read the [study notes](../../../docs/performance/budget/calibration.md).

### `budget-decision-order`

1 record, 185,221 bytes. Read the [study notes](../compare/budget/decision_order/README.md).

### `budget-exit`

2 records, 1,759,183 bytes. Read the [study notes](../../../docs/performance/budget/exit.md).

### `budget-halving`

4 records, 266,116 bytes. Read the [study notes](../../../docs/performance/budget/halving/README.md).

### `budget-leaf-cross`

2 records, 443,162 bytes. Read the [study notes](../../../docs/performance/budget/leaf-cross/protocol.md).

### `budget-menu-draws`

3 records, 1,816,471 bytes. Read the [study notes](../../../docs/performance/budget/menus/draws/attribution.md).

### `budget-menu-means`

2 records, 542,406 bytes. Read the [study notes](../../../docs/performance/budget/menus/means/README.md).

### `budget-menus`

9 records, 933,848 bytes. Read the [study notes](../../../docs/performance/budget/menus/README.md).

### `budget-paired-guard`

1 record, 767,212 bytes. Read the [study notes](../../../docs/performance/budget/paired-guard/protocol.md).

### `budget-paired-tail`

1 record, 215,084 bytes. Read the [study notes](../../../docs/performance/budget/paired-tail/README.md).

### `budget-policy-menu`

1 record, 83,297 bytes. Read the [study notes](../../../docs/performance/budget/policy-menu/README.md).

### `budget-pooled`

2 records, 236,647 bytes. Read the [study notes](../../../docs/performance/budget/pooled.md).

### `budget-ppo`

1 record, 108,336 bytes. Read the [study notes](../../../docs/performance/budget/ppo/README.md).

### `budget-prior-cross`

1 record, 433,757 bytes. Read the [study notes](../../../docs/performance/budget/prior-cross-protocol.md).

### `budget-regressions`

9 records, 104,273 bytes. Read the [study notes](../../../docs/performance/budget/adaptation.md).

### `budget-sampled-width`

3 records, 227,004 bytes. Read the [study notes](../../../docs/performance/budget/sampled-width.md).

### `budget-settled-sweeps`

4 records, 119,534 bytes. Read the [study notes](../../../docs/performance/budget/settled/sweeps/README.md).

### `budget-settled-timing`

4 records, 39,770 bytes. Read the [study notes](../../../docs/performance/budget/settled/sweeps/timing/README.md).

### `budget-slot-cross`

1 record, 1,440,716 bytes. Read the [study notes](../../../docs/performance/budget/slot-cross-protocol.md).

### `budget-support`

2 records, 327,566 bytes. Read the [study notes](../../../docs/performance/budget/support.md).

### `budget-verification`

11 records, 1,327,072 bytes. Read the [study notes](../../../docs/performance/budget/guard.md).

## `search/planning`

### `acquisition`

2 records, 33,197 bytes. Read the [study notes](../../../docs/design/details/acquisition.md).

### `replay-budget`

19 records, 983,475 bytes. Read the [study notes](../../../docs/design/details/replay-budget.md).

### `validation-tuning`

6 records, 267,383 bytes. Read the [study notes](../../../docs/design/tuning.md).

## `search/risk`

### `compute-budget`

8 records, 109,762,156 bytes. Read the [study notes](../compare/compute/risk/budget/README.md).

### `compute-commitment`

4 records, 23,453,772 bytes. Read the [study notes](../compare/compute/risk/commitment/README.md).

### `compute-deadline`

7 records, 7,944,377 bytes. Read the [study notes](../compare/compute/risk/deadline/README.md).

### `compute-execution`

9 records, 108,966,912 bytes. Read the [study notes](../compare/compute/risk/execution/README.md).

### `compute-flip`

8 records, 12,804,674 bytes. Read the [study notes](../compare/compute/risk/flip/README.md).

### `compute-minimum`

8 records, 85,193,154 bytes. Read the [study notes](../compare/compute/risk/minimum/README.md).

### `compute-paths`

8 records, 4,001,662 bytes. Read the [study notes](../compare/compute/risk/paths/README.md).

### `compute-refit`

8 records, 109,848,645 bytes. Read the [study notes](../compare/compute/risk/refit/README.md).

### `compute-risk`

16 records, 80,250,603 bytes. Read the [study notes](../compare/compute/risk/README.md).

### `compute-suffix`

8 records, 17,552,092 bytes. Read the [study notes](../compare/compute/risk/suffix/README.md).

### `compute-wait`

8 records, 5,592,194 bytes. Read the [study notes](../compare/compute/risk/wait/README.md).

## `search/transfer`

### `compute-alias`

4 records, 152,416 bytes. Read the [study notes](../compare/compute/transfer/alias/README.md).

### `compute-continuation`

4 records, 10,717,852 bytes. Read the [study notes](../compare/compute/transfer/continuation/README.md).

### `compute-drift`

4 records, 2,897,896 bytes. Read the [study notes](../compare/compute/transfer/drift/README.md).

### `compute-factorial`

2 records, 540,844 bytes. Read the [study notes](../compare/compute/transfer/factorial/README.md).

### `compute-forward`

1 record, 182,491 bytes. Read the [study notes](../compare/compute/transfer/forward/README.md).

### `compute-initial`

2 records, 255,388 bytes. Read the [study notes](../compare/compute/transfer/initial/README.md).

### `compute-layout`

2 records, 517,520 bytes. Read the [study notes](../compare/compute/transfer/layout/README.md).

### `compute-matched`

4 records, 1,648,076 bytes. Read the [study notes](../compare/compute/transfer/matched/README.md).

### `compute-sweep`

3 records, 395,328 bytes. Read the [study notes](../compare/compute/transfer/sweep/README.md).

### `compute-transfer`

8 records, 11,739,668 bytes. Read the [study notes](../compare/compute/transfer/README.md).

### `compute-units`

2 records, 430,228 bytes. Read the [study notes](../compare/compute/transfer/units/README.md).

### `general-budget-panels`

14 records, 524,681 bytes. Read the [study notes](../../../docs/alpha/generalization.md).

### `general-option-aliases`

2 records, 318,148 bytes. Read the [study notes](../../../docs/performance/generalization/option-aliases/README.md).

### `general-option-certificates`

2 records, 121,917 bytes. Read the [study notes](../../../docs/performance/generalization/option-certificates/README.md).

### `general-option-commitment`

2 records, 67,149 bytes. Read the [study notes](../../../docs/performance/generalization/option-commitment/README.md).

### `general-option-decomposition`

12 records, 708,239 bytes. Read the [study notes](../../../docs/performance/generalization/option-decomposition/README.md).

### `general-option-forks`

11 records, 802,150 bytes. Read the [study notes](../../../docs/performance/generalization/option-forks/README.md).

### `general-option-forks-timing`

3 records, 132,642 bytes. Read the [study notes](../../../docs/performance/generalization/option-forks/timing/README.md).

### `general-option-handoff`

12 records, 970,133 bytes. Read the [study notes](../../../docs/performance/generalization/option-handoff/README.md).

### `general-option-projection`

15 records, 866,884 bytes. Read the [study notes](../../../docs/performance/generalization/option-projection/crossing/README.md).

### `general-option-selection`

3 records, 512,206 bytes. Read the [study notes](../../../docs/performance/generalization/option-selection/README.md).

### `general-option-tail`

12 records, 659,349 bytes. Read the [study notes](../../../docs/performance/generalization/option-tail/README.md).

### `general-option-work`

3 records, 845,042 bytes. Read the [study notes](../../../docs/performance/generalization/option-work/README.md).

### `general-signal-allocation`

2 records, 287,532 bytes. Read the [study notes](../../../docs/performance/generalization/replication/allocation/README.md).

### `general-skill-evidence`

1 record, 5,767 bytes. Read the [study notes](../../../docs/performance/generalization/skill-evidence.md).

### `general-skill-transfer`

11 records, 194,937 bytes. Read the [study notes](../../../docs/design/details/skill-transfer.md).

### `general-transfer-budget`

2 records, 268,732 bytes. Read the [study notes](../../../docs/performance/generalization/transfer-budget/README.md).

### `general-transfer-countdown`

6 records, 140,543 bytes. Read the [study notes](../../../docs/performance/generalization/transfer-countdown/README.md).

### `general-transfer-noise`

1 record, 40,184 bytes. Read the [study notes](../../../docs/performance/generalization/noise-study/README.md).

### `general-transfer-shift`

19 records, 36,057,123 bytes. Read the [study notes](../../../docs/performance/generalization/transfer-budget/slippery/adaptive/shift/README.md).

### `general-transfer-slippery`

5 records, 6,873,172 bytes. Read the [study notes](../../../docs/performance/generalization/transfer-budget/slippery/README.md).

## `search/width`

### `compute-agreement`

4 records, 504,133 bytes. Read the [study notes](../compare/compute/width/agreement/README.md).

### `compute-alarm`

9 records, 21,733,667 bytes. Read the [study notes](../compare/compute/width/alarm/README.md).

### `compute-axis`

6 records, 403,452 bytes. Read the [study notes](../compare/compute/width/axis/README.md).

### `compute-backups`

8 records, 3,714,435 bytes. Read the [study notes](../compare/compute/width/backups/README.md).

### `compute-barriers`

4 records, 150,585 bytes. Read the [study notes](../compare/compute/width/barriers/README.md).

### `compute-clock`

1 record, 23,002,885 bytes. Read the [study notes](../compare/compute/width/clock/README.md).

### `compute-constant`

2 records, 3,221,353 bytes. Read the [study notes](../compare/compute/width/constant/README.md).

### `compute-contest`

12 records, 2,343,117 bytes. Read the [study notes](../compare/compute/width/contest/README.md).

### `compute-controls`

14 records, 20,183,495 bytes. Read the [study notes](../compare/compute/width/controls/README.md).

### `compute-coupling`

6 records, 766,450 bytes. Read the [study notes](../compare/compute/width/coupling/README.md).

### `compute-cut`

2 records, 1,151,442 bytes. Read the [study notes](../compare/compute/width/cut/README.md).

### `compute-defaults`

4 records, 5,534,842 bytes. Read the [study notes](../compare/compute/width/defaults/README.md).

### `compute-dependence`

8 records, 20,008,057 bytes. Read the [study notes](../compare/compute/width/dependence/README.md).

### `compute-divisor`

8 records, 730,672 bytes. Read the [study notes](../compare/compute/width/divisor/README.md).

### `compute-endgame`

9 records, 23,230,107 bytes. Read the [study notes](../compare/compute/width/endgame/README.md).

### `compute-evidence`

12 records, 19,782,329 bytes. Read the [study notes](../compare/compute/width/evidence/README.md).

### `compute-frontier`

4 records, 8,892,385 bytes. Read the [study notes](../compare/compute/width/frontier/README.md).

### `compute-generalize`

4 records, 13,309,701 bytes. Read the [study notes](../compare/compute/width/generalize/README.md).

### `compute-increment`

6 records, 11,075,625 bytes. Read the [study notes](../compare/compute/width/increment/README.md).

### `compute-latent`

8 records, 38,447,873 bytes. Read the [study notes](../compare/compute/width/latent/README.md).

### `compute-occupancy`

4 records, 15,988,298 bytes. Read the [study notes](../compare/compute/width/occupancy/README.md).

### `compute-opening`

15 records, 157,802 bytes. Read the [study notes](../compare/compute/width/opening/README.md).

### `compute-pooling`

13 records, 22,597,144 bytes. Read the [study notes](../compare/compute/width/pooling/README.md).

### `compute-precision`

4 records, 4,654,937 bytes. Read the [study notes](../compare/compute/width/precision/README.md).

### `compute-prediction`

8 records, 730,880 bytes. Read the [study notes](../compare/compute/width/prediction/README.md).

### `compute-priors`

12 records, 28,804,652 bytes. Read the [study notes](../compare/compute/width/priors/README.md).

### `compute-promises`

2 records, 1,223,999 bytes. Read the [study notes](../compare/compute/width/promises/README.md).

### `compute-proofs`

9 records, 23,215,417 bytes. Read the [study notes](../compare/compute/width/proofs/README.md).

### `compute-quotes`

4 records, 1,608,006 bytes. Read the [study notes](../compare/compute/width/quotes/README.md).

### `compute-recommend`

2 records, 5,379,707 bytes. Read the [study notes](../compare/compute/width/recommend/README.md).

### `compute-recycle`

10 records, 49,961,494 bytes. Read the [study notes](../compare/compute/width/recycle/README.md).

### `compute-redraw`

12 records, 1,598,781 bytes. Read the [study notes](../compare/compute/width/redraw/README.md).

### `compute-rejects`

8 records, 750,146 bytes. Read the [study notes](../compare/compute/width/rejects/README.md).

### `compute-respond`

7 records, 1,158,129 bytes. Read the [study notes](../compare/compute/width/respond/README.md).

### `compute-rivals`

3 records, 2,267,140 bytes. Read the [study notes](../compare/compute/width/rivals/README.md).

### `compute-schedule`

3 records, 22,886,611 bytes. Read the [study notes](../compare/compute/width/schedule/README.md).

### `compute-siblings`

4 records, 4,836,012 bytes. Read the [study notes](../compare/compute/width/siblings/README.md).

### `compute-slice`

11 records, 28,347,833 bytes. Read the [study notes](../compare/compute/width/slice/README.md).

### `compute-stop`

4 records, 32,989,696 bytes. Read the [study notes](../compare/compute/width/stop/README.md).

### `compute-sums`

2 records, 66,205 bytes. Read the [study notes](../compare/compute/width/sums/README.md).

### `compute-sweeps`

4 records, 512,547 bytes. Read the [study notes](../compare/compute/width/sweeps/README.md).

### `compute-switch`

2 records, 5,506,602 bytes. Read the [study notes](../compare/compute/width/switch/README.md).

### `compute-thirds`

11 records, 14,165,944 bytes. Read the [study notes](../compare/compute/width/thirds/README.md).

### `compute-ties`

4 records, 7,914,368 bytes. Read the [study notes](../compare/compute/width/ties/README.md).

### `compute-verify`

11 records, 10,965,056 bytes. Read the [study notes](../compare/compute/width/verify/README.md).

### `compute-veto`

10 records, 77,718,305 bytes. Read the [study notes](../compare/compute/width/veto/README.md).

### `compute-width`

16 records, 173,242,764 bytes. Read the [study notes](../compare/compute/width/README.md).

### `mdp-screening`

9 records, 34,295,214 bytes. Read the [study notes](../compare/compute/width/screening/permanent/README.md).

## `tests/inputs`

### `test-data`

2,187 records, 26,539,454 bytes. Read the [study notes](samples.md).
