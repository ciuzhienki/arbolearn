# A Direct Read for a Known Point Mass

An interior decision with one supported child can supply all players' continuations directly. The [implementation](../../../../../device/src/kernel/revalue.rs) keeps the existing postorder traversal on both CPU and CUDA. It requires no new mode or storage on the retained tree. This is a separate change from the [cooperative experiment](../wavefront/result.md).

## Why the Shortcut Is Exact

Keep the first occurrence of the largest payoff for the acting player. Use it for Argmax even if several actions tie. For greedy and Elite(1) use it only at a unique maximum. Epsilon must be exactly zero to take the greedy shortcut with several expanded children. A sole child also works for positive temperatures and nonzero exploration. For visits, preserve the visit mass. The number of expanded children still controls Elite validity. Zero mass never reaches a backup.

The [expectation](../../../../../device/src/kernel/expectation.rs) returns the first supported value for a constant continuation, including the sign of zero. This applies separately to each player for a point mass. Do not change the prediction, horizon, trace, or completion arithmetic. Keep ordinary weights when a policy is published, for chance, and for prior adjustments. A single visited chance outcome could have probability zero. The [test](../../../../../device/tests/forest.rs) alternates tie rules on a two-player game where only one player is indifferent.

### Paired Results

[Protocol](protocol.md) and [workloads](jobs.py). Two independent seed panels per backend. Each entry is the median of 48 world ratios (candidate time divided by original time), with simultaneous intervals from ranks 14 and 35. The main index combines labels, value, ranked estimates, and Argmax. All also includes softmax. Slower counts cover the 2,880 cells per panel exceeding both 10% and 5 μs. Control repeats the same reader in both arms.

| Host and Panel | Main | All | Main P95 | Slower | Control Main |
| --- | --- | --- | ---: | ---: | ---: |
| HW1 Arm A | .861 [.859, .866] | .886 [.884, .890] | .872 | 32 | .991 |
| HW1 Arm B | .866 [.863, .869] | .890 [.888, .892] | .878 | 47 | .990 |
| HW4 x86 A | .768 [.758, .774] | .799 [.792, .805] | .785 | 65 | .983 |
| HW4 x86 B | .764 [.755, .768] | .795 [.788, .800] | .785 | 37 | .975 |
| HW4 CUDA A | .703 [.688, .715] | .733 [.718, .743] | .735 | 86 | .997 |
| HW4 CUDA B | .693 [.685, .698] | .722 [.714, .727] | .718 | 70 | .995 |

All three met the registered thresholds. The x86 control favored the second implementation by up to 2.5%. On Arm the median value-only ratio across all shapes was 1.037. The two takeaway layouts reached about 1.09 for this readout, which uses interior visits. No median cell crossed the joint harm threshold on both panels. See the [separate process check](deployment.md).

Each backend checked 9,042,867 and 9,040,572 returned words in its two panels, before counting repeats. All timed calls and extra rule checks matched their own reference bit for bit. Peak retained tree space was 2,745,600 bytes. The single-step CUDA path correctly reports zero bytes. The audit now distinguishes it from a missing tree. Cross-machine checksums matched on both CPUs and on all four main readouts across CPUs and CUDA. Soft labels had 375 and 369 different CPU/CUDA checksums in 576 comparisons per panel in both versions. This test establishes within-backend equivalence.

The [support enumeration](support.py) checked 153,664 cases, including 38,968 shortcuts, against fully materialized weights. A first development build duplicated a private settings type and failed to compile. Sharing the type fixed it before timing. Successful AB and AA builds took 147 and 178 s on x86, 257 s together for Arm and 1,253 and 289 s with a partially warm CUDA dependency cache. Development and validation took 37, 27 and 183 s on x86, Arm, and GPU. Holdouts took 131, 86 and 200 s respectively, including startup and checks. HW4 had other CPU jobs and no competing GPU job. The Rust checks ran on 1.101.0. No decision speed or policy improvement follows directly from these readout measurements.

[Run the comparisons and check the archived records](reproduce.md).
