# Finding the Changes in a Complete Snapshot

A cache helped when the caller needed three decision summaries and only one observation had changed per order. On the tested CPU, finding these changes and updating the answers took 31% to 36% of the fastest alternative's steady time. On a complete replacement it took 121% to 129%. With only the best decision requested, every comparison favored a direct scan.

**Keep the direct methods available.** Neither contract cleared the [registered thresholds](protocol.md#decision-rule) for a general solution. Four of six dense replacements missed the limit of 1.25 for the three-rule method. All twelve comparisons missed their limits for max alone. Every primary ratio resolved. The [stage decisions](../../../../measurements/samples.md) (`gates.tsv`) end the experiment after A. No campaign result exists for the narrower menus or the three additional feeds planned for B.

## Work and Outcomes

These are synthetic CPU workloads. The sender supplies the entire new array, with no indication of which slots changed. A job selects the closest grade on Match or minimizes the larger of two delays on Bottleneck. The same inputs support both tasks. The three-rule service returns the best decision plus expected losses and modes under the prior and a forward KL policy. Max alone returns the best loss and its first slot. The integer representation makes each answer exact on this domain. See the [contract and proof](protocol.md#decision-contract).

Each request covers 512 orders with 256 options each. Single changes one slot in every order. Dense changes all slots. Each table entry is a median across three public keys, in microseconds per complete request. A process contributes the median of the last seven calls in its stream of ten. The final column gives the lowest and highest **paired** ratios across keys. Each denominator is the fastest of the other three methods for that same task, input, and key. See the [individual timings and reference choices](../../../../measurements/samples.md) (`services.tsv`).

| Output | Task | Feed | Scan | Blocks | Rows | Changes | Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Three | Match | Single | 117.08 | 172.84 | 129.40 | 36.40 | 0.306 to 0.317 |
| Three | Bottleneck | Single | 100.76 | 174.56 | 113.64 | 35.56 | 0.317 to 0.362 |
| Three | Match | Dense | 116.96 | 172.96 | 121.52 | 145.20 | 1.210 to 1.289 |
| Three | Bottleneck | Dense | 100.80 | 174.16 | 106.56 | 126.88 | 1.249 to 1.261 |
| Max | Match | Single | 21.76 | 4.04 | 19.68 | 26.36 | 6.046 to 6.590 |
| Max | Bottleneck | Single | 22.00 | 18.56 | 34.96 | 27.40 | 1.456 to 1.481 |
| Max | Match | Dense | 21.84 | 6.68 | 13.56 | 33.36 | 4.877 to 5.030 |
| Max | Bottleneck | Dense | 22.08 | 23.20 | 28.24 | 47.28 | 2.077 to 2.178 |

Scan was the fastest fixed three-rule implementation on every stream. This matters when assessing the value of the cache. The more elaborate Blocks reduction alone would have made the dense update look favorable. For max, Blocks can certify a zero loss after scanning only a prefix. It won all six Match comparisons and the three Single comparisons on Bottleneck.

The two contracts share the same detection work. On Single, each contract covered 30,720 row updates over all ten requests, two tasks, and three keys. Just 167 updates needed another scan to establish the three-rule winners. For max alone the count was 111. The lower count still produced a slower service. Saving a weighted reduction can pay for checking the old bytes. Finding a best slot may take less work than checking them.

The difference between tasks has a simple possible explanation. Under independent uniform four-bit grades the probability of zero loss in one slot is 1/16 on Match and 1/256 on Bottleneck. At probability p, the expected number of 16-slot blocks checked before finding a zero or exhausting the menu is the sum of (1 − p)^(16j) for j from 0 through 15. This gives 1.55 and 10.43 blocks, respectively. This calculation describes an ideal distribution. The worker did not count block visits. It cannot isolate branch prediction or cache effects.

On Dense the change detector reaches its rebuild threshold after comparing the first 128 slots in each row. It then copies all 256 current observations and performs the same reduction as Scan for three rules. It also saves the full new reply. This adds work to every row even when all winner certificates would survive.

## Cost Boundaries

The primary comparison starts with a validated input and includes delivery to the caller's output buffer. The following ranges use the same reference as the steady comparison on each key. Checked combines validation with service in the last seven calls. First and Ten charge setup, input generation, validation, and service through the indicated call. They exclude the experimental serialization and external audit.

| Output | Feed | Checked Ratio | First Ratio | Ten Ratio |
| --- | --- | --- | --- | --- |
| Three | Single | 0.323 to 0.380 | 0.935 to 1.007 | 0.680 to 0.743 |
| Three | Dense | 1.203 to 1.280 | 0.972 to 1.062 | 1.023 to 1.049 |
| Max | Single | 1.402 to 4.231 | 0.965 to 1.099 | 1.060 to 1.315 |
| Max | Dense | 1.953 to 3.794 | 0.963 to 1.046 | 1.047 to 1.067 |

An input already available from the caller need not pay the synthetic generator's cost. Removing all generation from Ten while retaining validation, preparation, and service gives three-rule ratios of 0.527 to 0.616 on Single and 1.129 to 1.225 on Dense. Changes retained 143,360 bytes for three rules or 132,096 bytes for max alone. The direct methods kept 2,048 or zero bytes respectively. All paths also borrow the static inputs and use the caller's observations and reply buffers.

The [prior pricing experiment](../pricing/README.md) tested explicit edit lists. This test changes the tasks, scores, and shapes. It establishes that a sparse effect can survive finding the differences on the consumer. No ratio here measures the incremental benefit of transmitting a list. The registered result calls for **deferring** general adoption. A useful trigger for further work would be a source that repeatedly requests multiple policies, with measured change density and consecutive snapshots already available. Evaluate any new implementation on independent streams containing bursts and winner losses.

## Evidence

On 30 December 2026 the [registered binary](../../../../measurements/samples.md) (`lock.json`) completed 96 solver and 12 reference processes on Arm Linux, [HW1](../../../../measurements/hardware.md), logical CPU 2, nice 15, in a four-CPU guest. The compiler was Rust 1.101.0 with LLVM 23.1.8, using Zig 0.17.1 for linking. Each process received the same static fields, initial observations, and successive snapshots as its paired reference. Every answer matched the complete reference or its max projection by SHA-256. Output checks covered 191,324,160 generated bytes. The minimum steady median was 4,000 nanoseconds against an empty interval median of 80 nanoseconds in every process.

Total campaign wall time was 1.971 seconds. Child CPU time was 1.039 seconds, including 0.337 seconds for the independent oracle. File checks and reference extraction took 0.651 seconds of wall time. Across the child process intervals, 0.404 seconds lay outside the worker's instrumented sections, including launch, calibration, printing, and polling. Peak child RSS was 26,852 KiB and can include the launcher. The nine primary and development records total 311,091 bytes. Each architecture passed the six Rust checks. A separate development stream of 90 processes on each of x86-64 and Arm yielded matching inputs, replies, and work counts.

The three keys and one guest describe an engineering screen. The fastest fixed reference benefits from selection in hindsight. Each stream used one process per method with no repeat after a slow observation. Resolution bounds provide no estimate of interference. The 1.25 boundary is particularly close on several dense comparisons. A threshold miss identifies an unmet condition, with no statistical claim about the true ratio. These results leave both the project defaults and its public API unchanged.

See [reproduction and offline review](reproduce.md) for archive checks, development tests, and fresh measurement instructions.
