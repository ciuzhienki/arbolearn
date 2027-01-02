# Rechecking the Separate Programs

The final implementation reads a known point mass directly and can recover the visit denominator at the first linked child. The register is in [deployment.md](deployment.md) and [visits.md](visits.md). The reference for each timing is the original library before both changes. Every variant here has its own executable.

## Why the First Reduction Needed a Second One

With the [first shortcut](README.md) alone, the warm index for labels, rank, Argmax, and value fell to 0.909 of the original on HW1 Arm, 0.810 on HW4 x86, and 0.681 on HW4 CUDA. The corresponding five-task indices, including softmax, were 0.934, 0.840, and 0.710. But the Arm value task, which uses visits, took 8.4% longer overall and 17.5% longer in the wide shape. The simultaneous upper limits on the four-task index were 0.914, 0.837, and 0.712. An aggregate win hid a repeatable local loss.

At a non-root decision with at least one link, one visit installed the prediction. Every other visit advanced exactly one child. The children are private to this node. The sum of their visits equals the node's count minus one. An unlinked horizon node can have many visits and must keep its prediction. Consequently the [reader](../../../../../device/src/kernel/revalue.rs) searches for a link before using the identity. A single linked child carrying the full mass supplies all player values. Otherwise each visited weight is already available as a child count. Exact cancellation and overflow recovery also use this count. Keep ordinary published policies, chance weights and the one-step column layout. The argument requires tree ownership. It could fail for a graph with shared children.

Three [development variants](visit_build.py) missed the Arm gate. Their validation wide visit ratios were 1.252, 1.118, and 1.121. In the generated Arm code the layout test moved inside the expectation loop. Keep the ordinary expectation at the call site and separate the exceptional arithmetic. This single correction had visit, wide, and overall validation ratios 0.912, 0.912, and 0.848. The correction preserves the arithmetic order. The Arm experiment supports a code generation explanation. Hardware counters were unavailable.

### Confirmation

Each entry gives the warm median of 12 alternating process pairs on 48 new worlds per panel. The brackets are the observed range, used as conservative simultaneous limits under the independence assumption in [the design](visits.md). The second x86 registration uses two additional keys and a reserved physical core. First includes constructing the first forest from ready inputs and its first label call. Wall is the sum of the original / changed process durations in seconds, including compilation inside the GPU runtime, checks, startup, warmup, and output. These quantities answer different questions.

| Host, Panel | Four Tasks | All Five | Visits | Wide Visits | First | Wall (Seconds) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| HW1 Arm A | .825 [.817, .831] | .848 [.842, .853] | .915 | .914 | .942 | 18.97 / 16.22 |
| HW1 Arm B | .826 [.821, .831] | .849 [.845, .858] | .921 | .919 | .977 | 18.96 / 16.25 |
| HW4 x86 A | .673 [.482, 1.097] | .702 [.497, 1.129] | .776 | .689 | .913 | 47.27 / 34.17 |
| HW4 x86 B | .667 [.636, .694] | .692 [.665, .726] | .759 | .791 | .956 | 35.85 / 25.96 |
| HW4 x86 reserved A | .681 [.615, .701] | .709 [.631, .739] | .781 | .733 | .960 | 34.06 / 24.90 |
| HW4 x86 reserved B | .673 [.607, .814] | .704 [.633, .853] | .773 | .788 | .947 | 36.92 / 27.44 |
| HW4 CUDA A | .696 [.670, .705] | .729 [.703, .739] | .933 | .928 | 1.000 | 166.20 / 167.10 |
| HW4 CUDA B | .641 [.579, .703] | .680 [.609, .732] | .898 | .956 | 1.004 | 272.19 / 234.17 |

Arm upper limits on wide visits were 0.930 and 0.933. The original x86 A failed both primary upper limits. Independent checks ran intermittently on its SMT sibling. Replaying the same worlds with the sibling idle or consistently busy gave four-task ratios 0.678 / 0.678 and 0.681 / 0.677. Busy wall times nearly doubled. Varying contention is plausible. Keep the x86 recommendation conditional. The order gap on wide visits reached 0.134 in the original A and 0.107 in reserved B. Both reserved B orders still favored the candidate (0.862 and 0.756). No backend repeated a shape regression above both 10% and 5 μs. CUDA session costs varied considerably. The evidence supports faster hot reads. A fresh process can cost more.

### Checks and Cost

Original and changed programs returned matching hashes and retained bytes on every case, including 9,042,447 and 9,039,927 public words per backend. The two CPUs matched. Across CPU and CUDA, 376 and 373 of 576 soft-label hashes differed per panel in both versions. All other tasks matched. The separate [support check](support.py) also compared 153,664 cases to the materialized expectation. Keep the existing allocation and rules.

Separate Direct runs took 47, 119, and 445 s on Arm, x86, and CUDA. Both Arm screens took 199 s combined. Lean took 120 and 234 s to compile on x86 and CUDA with warm dependencies. Confirmation including checks took 80, 144 and 843 s on the three backends. The sibling test took 360 s and the independent reserved test 125 s. See [reproduction](reproduce.md).
