# When to Interrupt a Transferred Skill

**Checking later commands helped on the slippery cliff and hurt on the large slippery lake.** Across 16 fresh fits per task, the same review schedule beat uninterrupted execution on 15 cliff fits and lost on all 16 large lake fits. It still lost to primitive play on 14 cliff fits. These results support keeping review optional.

The [first study](views.md) transferred one skill from a 12-cell corridor to 14 targets. A local projection lets the skill use its familiar coordinates while the primitive actor keeps the original observation. The distinction mattered at a door that looks the same on the way out and back. Preserving the actor's information accounted for the entire return advantage there. Elsewhere a skill could agree with the first action and then walk into a hole.

The [follow-up](protocol.md) holds the actor P fixed within each fit. L starts the skill when its first command agrees with P. S also checks the second command. R checks commands 2, 4, 8, 16, 32, and 64 of each invocation. A disagreement returns control before the action. F checks every continuation. All five policies use the same starts, dynamics streams, and draws indexed by physical time.

A [crossing with a changing light](crossing/README.md) tests a new pair of dynamics. Periodic review helped when an unsafe move ended the episode, yet still lost to deciding at every step on 158 of 224 fits. All 53 extra failures of the validated policy occurred after the skill restarted. Comparing only average return can hide that risk.

## Results by Fit

Each entry counts fits with higher, tied, and lower mean discounted return over 1,024 paired test episodes. The replay revisits the original 224 fits after seeing their failures. Each new panel uses eight fresh blocks on the same 14 tasks. Only the two new panels count toward the last column.

| Comparison | Replay | First | Second | Both New Panels |
| --- | ---: | ---: | ---: | ---: |
| L versus P | 39 / 137 / 48 | 16 / 67 / 29 | 12 / 69 / 31 | 28 / 136 / 60 |
| S versus P | 41 / 141 / 42 | 16 / 68 / 28 | 11 / 73 / 28 | 27 / 141 / 56 |
| R versus P | 42 / 145 / 37 | 16 / 71 / 25 | 12 / 74 / 26 | 28 / 145 / 51 |
| R versus L | 48 / 138 / 38 | 25 / 69 / 18 | 29 / 70 / 13 | 54 / 139 / 31 |
| A, validate L against P | 31 / 192 / 1 | 13 / 98 / 1 | 10 / 101 / 1 | 23 / 199 / 2 |
| V, validate L, S, and R against P | 47 / 174 / 3 | 18 / 91 / 3 | 14 / 97 / 1 | 32 / 188 / 4 |
| V versus A | 19 / 200 / 5 | 6 / 101 / 5 | 5 / 106 / 1 | 11 / 207 / 6 |

L lost to P on 60 fresh fits. R turned nine of those losses into wins and four into ties. The other 47 remained losses. R also turned four of L's 28 wins into losses and six into ties. One original tie became a win.

L lost to P on 25,291 of 229,376 fresh test starts. R recovered 17,707 of those to at least a tie, but lost on 372 starts where L had tied or won. R also gave up 4,428 of L's 6,840 wins. The [raw rows](../../../../crates/bench/measurements/index.md#general-option-projection) count both directions even on fits where validation rejected the skill.

## Where the Changes Came From

The table shows the mean change in discounted return for R minus L, in each task's own units. The last column compares R with P. The [full table](../../../../crates/bench/measurements/samples.md) (`effects.csv`) includes every task, both validation choices, and paired standard errors across fits.

| Task | Replay | First | Second | Both New Panels | R versus P on New Fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slippery cliff | +71.718910 | +66.724353 | +69.166209 | +67.945281 | −1.978882 |
| Slippery middle hole | +0.099775 | +0.149766 | +0.197169 | +0.173467 | −0.002097 |
| Slippery bend | +0.050187 | +0.040938 | +0.041356 | +0.041147 | −0.007183 |
| Standard slippery lake | +0.012748 | +0.014743 | +0.012074 | +0.013408 | −0.005702 |
| Large slippery lake | −0.002415 | −0.002995 | −0.004200 | −0.003597 | +0.000096 |
| Slippery open grid | −0.022379 | −0.003701 | −0.002429 | −0.003065 | +0.000235 |

On the [slippery cliff replay at block 2012](../../../../crates/bench/measurements/index.md#general-option-projection), R reduced L's 920 losses to 53. All 1,024 R episodes still timed out. R needed 59,605 outer decisions and 8,291 checks, more actor calls than P's 65,536. On the large lake, L reached the goal on 280 fresh tests and R on 116. The 16 paired differences averaged −0.003597 with standard error 0.000975.

On the [dry middle grid at block 2104](../../../../crates/bench/measurements/index.md#general-option-projection), P timed out every time. L and S fell into the hole in five steps. R reached the goal on every start, averaging 13 steps and five outer decisions. F reproduced P's timeouts. The [detour test](../../../../crates/bench/compare/options/projection/tests.rs) moves a hole to show how a useful turn can fall between checks.

## Choosing a Policy

V chose P on 188 fresh fits, L on 19, S on four, and R on 13. Compared with A, it added nine wins against P and two losses. The two original losses persisted. On [slippery bend 2110](../../../../crates/bench/measurements/index.md#general-option-projection), switching from P to R gained 0.140108 with paired standard error 0.007801. All four losses below came from selecting R. Each gain compares R with P.

| Task | Block | Validation Gain | Test Gain | Test Standard Error | Test Wins / Ties / Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slippery middle hole | [2106](../../../../crates/bench/measurements/index.md#general-option-projection) | +0.001516 | −0.003452 | 0.001820 | 225 / 711 / 88 |
| Slippery middle hole | [2108](../../../../crates/bench/measurements/index.md#general-option-projection) | +0.000493 | −0.002807 | 0.001784 | 7 / 1,003 / 14 |
| Standard slippery lake | [2106](../../../../crates/bench/measurements/index.md#general-option-projection) | +0.015243 | −0.004065 | 0.004798 | 19 / 979 / 26 |
| Standard slippery lake | [2112](../../../../crates/bench/measurements/index.md#general-option-projection) | +0.003365 | −0.003796 | 0.002033 | 4 / 1,008 / 12 |

On middle hole 2106, R won more episodes than it lost. A single loss at seed 210620021 cost 0.652836 in discounted return. Counting wins alone misses the size of those losses. The two standard lake losses also occurred under A.

## What Review Cost

The new training logs used 39,222,071 physical steps. Validation took 3,533,784 steps for A and 7,159,200 for V at 256 starts per fit and policy. Running F as well brought the total to 9,066,345. The selectors therefore used unequal validation budgets.

| Policy | Test Steps | Outer Decisions | Checks | Actor Calls | Interruptions | Failed Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 7,645,849 | 7,645,849 | 0 | 7,645,849 | 0 | 130,699 |
| L | 6,512,711 | 5,130,902 | 0 | 5,130,902 | 0 | 144,620 |
| S | 7,110,026 | 5,893,527 | 304,654 | 6,198,181 | 155,580 | 139,397 |
| R | 7,395,653 | 6,371,069 | 603,773 | 6,974,842 | 250,792 | 132,576 |
| F | 7,645,849 | 6,696,900 | 1,272,676 | 7,969,576 | 323,727 | 130,699 |
| A | 7,405,760 | 7,182,845 | 0 | 7,182,845 | 0 | 128,688 |
| V | 7,327,354 | 7,049,765 | 58,880 | 7,108,645 | 27,556 | 126,851 |

Actor calls count outer decisions plus checks. Each interruption requires the actor to resume on the same draw. F therefore used one extra call per interruption while reproducing P's physical actions on all 573,440 validation and test starts across replay and new fits. The [live check](../../../../crates/bench/compare/options/projection/review.rs) compares whole action sequences. The archive records aggregate costs. R also made 6,075,178 previews and 1,713,753 controller queries. We did not measure elapsed time.

The two replications vary the seeds while reusing the same tasks, hand-written maps, and source skill. Return units differ across tasks, and tasks within a block share seeds. Treat the fit counts as descriptive. To repeat the panels or resume an interrupted run, follow the [reproduction steps](reproduce.md).
