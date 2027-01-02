# What the Outer Policy Can See

The [controller adapter](../../../../src/rl/options/_projected.rs) gives the transferred skill a column or a short sequence of local keys. The outer policy can still see the original position. In the [experiment](../../../../crates/bench/compare/options/projection/mod.rs), each of 224 fits used a single log of 4,096 uniform episodes. Two primitive actors estimated returns from the same transitions. P used the original observation. G grouped states by the projected key.

L lets P invoke the projected skill. W lets G invoke the same skill by projecting the entire environment. They start the skill only when its first command matches their own. N swaps east and west inside the local skill. U picks uniform primitives. The [protocol](protocol.md) specifies the maps and the streams for training, validation, and testing. The [execution loop](../../../../crates/bench/compare/options/projection/play.rs) runs every physical transition, with at most 64 per episode.

## Separating the Effects

J denotes the sample mean discounted return over 1,024 test episodes. For each fit the following identity separates the primitive policy difference from both skill effects.

```text
J(L) − J(W) = [J(P) − J(G)] + [J(L) − J(P)] − [J(W) − J(G)]
```

Each entry below counts fits with higher, tied, and lower test J. The two panels have eight training blocks per task. They share familiar task definitions and one frozen source skill.

| Comparison | First Panel | Second Panel | Both |
| --- | ---: | ---: | ---: |
| P versus G, original observations | 41 / 58 / 13 | 33 / 62 / 17 | 74 / 120 / 30 |
| L versus P, local skill | 20 / 69 / 23 | 19 / 68 / 25 | 39 / 137 / 48 |
| W versus G, whole environment | 12 / 96 / 4 | 11 / 94 / 7 | 23 / 190 / 11 |
| L versus W | 29 / 69 / 14 | 26 / 70 / 16 | 55 / 139 / 30 |
| N versus P, reversed direction | 6 / 86 / 20 | 7 / 83 / 22 | 13 / 169 / 42 |
| Validated L versus P | 17 / 95 / 0 | 14 / 97 / 1 | 31 / 192 / 1 |
| Validated W versus G | 12 / 99 / 1 | 9 / 101 / 2 | 21 / 200 / 3 |
| Validated L versus validated W | 39 / 61 / 12 | 33 / 64 / 15 | 72 / 125 / 27 |

Of the 55 fits where L beat W, 20 had no measured change from either skill relative to its own primitive actor. The visible key accounts for 16. P and L reached the goal on all 16,384 tests. G and W failed every time. The entire +0.885293 came from distinguishing the two visits to the door. The skill reduced outer decisions from five to four at the same five physical steps. Hiding the key before both views removed the advantage.

On [dry bend 2013](../../../../crates/bench/measurements/index.md#general-option-projection), L reached the goal in 13 physical steps and three decisions on every test. P timed out every time. The gain was +0.693842. On the other 15 dry bend fits L tied P. These seeds cannot establish that the skill handles new obstacles reliably.

## Harmful Commitments

On [slippery cliff 2012](../../../../crates/bench/measurements/index.md#general-option-projection), L agreed with P at initiation on 1,013 of 1,024 episodes. P and L both timed out throughout. L cut outer decisions from 65,536 to 19,865 while **reducing J from −29.649511 to −224.654923**. It lost 920 paired episodes and won none. The worst seed, 201220730, lost 986.487101. Validation rejected L. W never started on this fit. N matched the 64-step timeout reward of −64 with just one decision per episode. The reversed direction sometimes improved return simply by avoiding cliff penalties without reaching the goal.

On [standard slippery lake 2015](../../../../crates/bench/measurements/index.md#general-option-projection), validation retained L on a paired gain of +0.000274 over 256 episodes. Test J fell from 0.039287 to 0.024919, a difference of −0.014367 with paired standard error 0.006605. There were 33 wins, 54 losses, and 937 ties. W and L each invoked the skill once per test. The skill controlled 5,081 of 5,633 steps in each arm. W and L tied on every paired return, but the gains against their respective primitive actors differed. This was the only retained loss for L. W retained losses on bend 2007 and standard lake 2014 and 2015.

## Interaction Costs

Across both panels the shared training logs cost 39,221,502 physical steps. Full validation across the six arms took 11,986,620 further steps. Each test arm ran 229,376 episodes. Each training block supplies the same test starts across arms. The counts below include unselected candidates and every inactive episode.

| Arm | Test Steps | Outer Decisions | Active Episodes | Skill Starts | Steps Inside the Skill | Failed Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U | 9,798,257 | 9,798,257 | 0 | 0 | 0 | 222,185 |
| P | 7,814,456 | 7,814,456 | 0 | 0 | 0 | 137,603 |
| G | 8,188,276 | 8,188,276 | 0 | 0 | 0 | 166,307 |
| W | 7,163,762 | 6,291,157 | 131,166 | 131,726 | 1,004,331 | 166,153 |
| L | 6,565,078 | 5,225,724 | 160,096 | 165,131 | 1,504,485 | 145,450 |
| N | 8,382,228 | 3,375,551 | 88,703 | 88,703 | 5,095,380 | 144,916 |

L never started on 48 fits, W on 93, and N on 129. Every episode without a start matched its own primitive control on reward, duration, decisions, and termination. L also paid for 4,907,493 first-command previews and 1,560,462 controller queries in execution. A failure at a hole can end a run early, so fewer physical steps alone do not establish an improvement. The [follow-up](README.md) measures how much extra work it takes to check later commands.
