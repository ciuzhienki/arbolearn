# Experiments of the Sixth Stage

These runs measure the library against the search of `medit` for play: speed, strength at equal visits, and strength at equal time. The rules, written before the runs, are in `docs/verification.md` (play performance).

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## Speed

### First Run

`medit speed` on 20 positions of 9 by 9 Go with the network `checkpoints/go9`, 1600 visits from an empty tree, packets of 8, each engine in a block of 3 runs with `medit` first.

| Threads | `medit` | Library | Ratio |
|---|---|---|---|
| 1 | 1615 | 1513 | 93.7 % |
| 2 | 1653 | 1603 | 97.0 % |
| 4 | 2362 | 3130 | 132.5 % |

Speeds are median visits per second. At one thread the library fell short by more than the tolerance of 5 %, which the rule treats as a fault to find. A second invocation with one run each gave 1624 against 1442 at one thread and 1990 against 2920 at four, so the same engine moved by up to 16 % between invocations, and the test was corrected to alternate the engines.

### Diagnosis

Counting the evaluator calls showed the same work at one thread: 4020 calls with an average of 7.95 positions for both engines. At four threads `medit` averaged 5.96 positions per call against 7.94 for the library, because the virtual losses of its threads collide on the same leaves and shrink their batches, while packets spill to other edges instead. This is why the library is faster with threads.

An evaluator of no cost, uniform priors and even values, isolates the cost of the searches on the CPU: `medit` reached 105742 visits per second and the library 51913. A profile with the call graph tool of Valgrind found the moves of a position generated three times per evaluated node in the library: by the evaluator, which needs them for its priors, by the adapter of `medit`, which matched priors to the order of `legal_actions`, and by routing, which listed the edges of each new node. `medit` generates them once, in the evaluator. Generating moves with the check of superko took about 36 % of the time of the whole run beyond what `medit` spends.

Two changes removed the extra moves. The evaluation now lists the actions with their priors, so routing creates a node without edges and its evaluation writes them, and the adapter of `medit` passes the moves and priors of its evaluators through as they come. With the evaluator of no cost the library then reached 92310 visits per second against 102411 for `medit`. Most of the rest is the recomputation of every visited edge of a node at each backup, which the second stage chose for graphs. It costs about 1 µs per visit, against about 75 µs per visit of the network at packets of 8.

### Corrected Run

The same positions and settings, with the engines alternating which goes first in 5 pairs of runs. Speeds are medians of visits per second; the ratio is the median of the 5 paired ratios.

| Threads | `medit` | Library | Ratio | Positions per Call, `medit` | Positions per Call, Library |
|---|---|---|---|---|---|
| 1 | 1580 | 1538 | 98.8 % | 7.95 | 7.95 |
| 2 | 1577 | 1582 | 106.5 % | 7.88 | 7.94 |
| 4 | 2293 | 3162 | 139.6 % | 5.71 | 7.94 |

At one thread the shortfall of 1.2 % lies within the tolerance, so there is no fault to find; the paired ratios ranged from 94.5 to 101.9 %. The rule asks the library to be at least as fast at every thread count, which it misses at one thread by that margin and meets at two and four. Two threads gain little over one for either engine with this network, and four threads give the library 40 % more visits per second, because its batches stay full.

## Equal Visits

The library with PUCT at every node, its tree kept and counted toward the visits, and one thread played the search of `medit` at 800 visits with packets of 8, 8 games at a time. The run stopped at 160 of its 200 games when the session that ran it ended, with 65 wins for the library and 95 losses, 40.6 %, a 95 % interval of about 33 to 49 %. Forty more games could not raise the upper bound to 50 % unless the library won about two thirds of them, against two fifths so far. The calibration of the strength tests had found the same share without reuse, 16 of 40 games, so reuse closes nothing, and the rule asks for the cause before the match at equal time.

The two searches share the rule of PUCT, its constants, the value of unvisited edges, and the played action. They differ in how a batch spreads. `medit` descends once per leaf and counts each visit in flight as a loss on its path, a virtual loss with values of minus one, so the next descent of the batch avoids it. The library routes a packet at once by water-filling, with values frozen and visits in flight only in the exploration term (`docs/design/allocation.md`, packet semantics), a rule chosen on Othello endgames with evaluators on the CPU and marked there for review once a network plays. Two diagnostic matches of 100 games, with one visit per batch, separate the two: the library against `medit`, and the library with packets of 8 against itself with packets of 1.

### Diagnostic Matches

Written before the runs, with the rule in `docs/verification.md` (play performance, diagnosis and repair of equal visits). Every match runs from `medit`, rebuilt against the working tree of the library, with the network `checkpoints/go9`, 800 visits, one thread per player, 8 games at a time, and `--score-utility 0`; the library keeps its tree and counts it toward the visits, the default `reuse=keep`, and uses PUCT at every node, `candidates=0`. Logs and records go to `logs/stage6-d<n>/` in `medit`.

- D1, the spread of a batch removed: `medit match --a 'mcts,interior=puct,candidates=0:checkpoints/go9' --b checkpoints/go9 --games 100 --visits 800 --batch 1 --threads 1 --jobs 8 --score-utility 0 --sgf logs/stage6-d1`.
- D2, packets against single visits: `medit match --a 'mcts,interior=puct,candidates=0,batch=8:checkpoints/go9' --b 'mcts,interior=puct,candidates=0,batch=1:checkpoints/go9' --games 100 --visits 800 --threads 1 --jobs 8 --score-utility 0 --sgf logs/stage6-d2`.
- D3, which counts only if the packets lose D2: The arm A of D2 with `loss=-1` after `interior=puct`, against the same arm B, with `--sgf logs/stage6-d3`.

To use the machine, the three matches run at the same time; D3 runs before D2 is known, and its result is set aside unless the packets lose D2, so the rule decides as written. Matches at equal visits do not depend on the speed of the machine.

#### Results

| Match | Games | Win Rate of Arm A | 95 % Interval |
|---|---|---|---|
| D1, the library against `medit`, one visit per batch | 100 | 51.0 % | 41.3 to 60.6 % |
| D2, the library with packets of 8 against itself with packets of 1 | 100 | 47.0 % | 37.5 to 56.7 % |
| D3, packets of 8 with a virtual loss against packets of 1 | 100 | 48.0 % | 38.5 to 57.7 % |

With one visit per batch the library plays even with `medit`, so the rest of the search loses nothing and the 40.6 % of the first match at equal visits lies in how a batch spreads. The packets of the library did not lose D2, whose upper bound is above 50 %, so by the rule D3 is set aside, the virtual loss is not adopted, and the cause is searched further; D3 would not have passed anyway, with its lower bound below 40 %.

The link that no match has measured is what batches of 8 do to `medit` itself, whose threads spread by a virtual loss of minus one. D4, written before its run, measures it against the arm A of D1 as a fixed reference: `medit match --a 'mcts,interior=puct,candidates=0,batch=1:checkpoints/go9' --b checkpoints/go9 --games 100 --visits 800 --batch 8 --threads 1 --jobs 8 --score-utility 0 --sgf logs/stage6-d4`, the settings of D1 except that `medit` takes packets of 8. If the upper bound of the reference is below 50 %, batches of 8 make `medit` stronger than one visit per batch does, and the gap at equal visits lies in what `medit` gains from its virtual loss rather than in what the library loses; if its lower bound is at least 45 %, `medit` gains nothing and the gap of the first match stays unexplained, to be measured again in full.

| Match | Games | Win Rate of Arm A | 95 % Interval |
|---|---|---|---|
| D4, the arm A of D1 against `medit` with packets of 8 | 100 | 61.0 % | 51.2 to 70.0 % |

The lower bound of the reference is above 45 %, so by the rule `medit` gains nothing from batches of 8; it even plays somewhat worse with them than with one visit per batch, against which the same reference scored 51.0 %. Together, the library and `medit` play even at one visit per batch, the library loses at most a few points to its own packets, and `medit` loses some to its virtual loss, which predicts the library above half at equal visits with packets of 8 on both sides, not the 40.6 % of the first match, which ran on an earlier working tree of the library. By the rule of D4, the match at equal visits runs again in full under its rule in `docs/verification.md`, on the build of the diagnostic matches: `medit match --a 'mcts,interior=puct,candidates=0:checkpoints/go9' --b checkpoints/go9 --games 200 --visits 800 --batch 8 --threads 1 --jobs 8 --score-utility 0 --sgf logs/stage6-ev2`.

| Match | Games | Win Rate of the Library | 95 % Interval |
|---|---|---|---|
| Equal visits run again, L against M at 800 visits, one thread, packets of 8 | 200 | 48.0 % | 41.2 to 54.9 % |

The library won 29 of 100 games as Black and 67 of 100 as White, an estimate of -14 Elo, from -62 to +34. Neither bound decides. The upper bound is above 50 %, so the library is not found weaker and no cause needs finding before the match at equal time, but the lower bound is below 45 %, so the rule does not accept it, and the exit gate stays open on this point. With D1, where the two searches played even at one visit per batch, the matches put the library within a few points of `medit` at equal visits.

### Equal Time

Written before its run, from the rule in `docs/verification.md` (play performance): L plays M in 200 games with 2 threads each, 4 games at a time, a cap of 100000 visits, and 500 ms per move, which the corrected speed test chose: M reached 1577 visits per second at 2 threads there, so 500 ms gives it about 790 visits from an empty tree. Four games share the GPU here, where one search had it alone in the speed test, so both engines may reach fewer visits than that; their time stays equal. The command runs on the build of D4 and of the match at equal visits, with nothing else running on the machine: `medit match --a 'mcts,interior=puct,candidates=0:checkpoints/go9' --b checkpoints/go9 --games 200 --visits 100000 --batch 8 --threads 2 --jobs 4 --move-time 500 --score-utility 0 --sgf logs/stage6-et`. By the rule, L is stronger at equal time if the lower bound of its interval is above 50 %, not weaker if it is at least 45 %, and weaker if the upper bound is below 50 %.

The match stopped after 131 games, when the session that ran it ended: the library had won 15 of 66 games as Black and 37 of 65 as White. Written before the rest was played: the remaining 69 games run under the same settings on an otherwise idle machine, with `medit` named first, so that it takes Black in 35 of them and each engine ends with 100 games of each color, and with `--seed 1`, so that the openings differ from those already played: `medit match --a checkpoints/go9 --b 'mcts,interior=puct,candidates=0:checkpoints/go9' --games 69 --visits 100000 --batch 8 --threads 2 --jobs 4 --move-time 500 --score-utility 0 --seed 1 --sgf logs/stage6-et2`. The two parts add up to the 200 games of the rule.

| Match | Games | Win Rate of the Library | 95 % Interval |
|---|---|---|---|
| Equal time, 500 ms per move, 2 threads, both parts | 200 | 41.5 % | 34.9 to 48.4 % |
| First part, 131 games | 131 | 39.7 % | |
| Second part, 69 games, seed 1 | 69 | 44.9 % | 33.8 to 56.6 % |

The library won 25 of 100 games as Black and 58 of 100 as White. The upper bound is below 50 %, so by the rule the library is weaker than `medit` at equal time, and the exit gate of the sixth stage is not met. At equal visits the two play within a few points of each other, and the speed test found the library faster at two threads, so the loss at equal time points to how many visits each engine reaches per move under the conditions of the match, four games sharing the network and two threads each, which the speed test, one search at a time, did not reproduce; measuring that is the next step.

#### Visits per Move at Equal Time

A diagnosis, written before its runs, that decides nothing by itself. A build of `medit` with debug assertions on, kept apart from the build of the matches, writes the trace line that each player logs for every move, with its visits and its time. It plays 8 games under the settings of the match at equal time, 4 at a time, and 8 more one at a time, as in the speed test, logs in `logs/stage6-visits-4/` and `logs/stage6-visits-1/` of `medit`. The mean visits per move of each engine in each condition show whether the library reaches fewer visits than `medit` when games share the network, which would explain the loss at equal time while equal visits play even.

| Condition | Moves of Each Engine | Mean Visits per Move, Library | Mean Visits per Move, `medit` | Mean Time per Move, Library and `medit` |
|---|---|---|---|---|
| 4 games at a time, as in the match | 422 | 597 | 765 | 533 and 555 ms |
| 1 game at a time, as in the speed test | 533 and 529 | 956 | 929 | 510 and 517 ms |

Alone, the library reaches 3 % more visits per move than `medit`, as the speed test found; when four games share the network it reaches 22 % fewer, in the same time. The debug assertions of that build do not slow both engines alike, though: the threaded driver checks after every evaluation that it lists the legal actions of its state, which repeats the generation of moves with superko on the thread that routes, and that costs most when games compete for the cores. The same 16 games therefore ran again on a build whose only change is that it writes trace lines in release, from a copy of `medit` outside its tree, logs in `logs/stage6-visits-4r/` and `logs/stage6-visits-1r/`.

| Condition, Release Build | Moves of Each Engine | Mean Visits per Move, Library | Mean Visits per Move, `medit` | Mean Time per Move, Library and `medit` |
|---|---|---|---|---|
| 4 games at a time, as in the match | 431 and 428 | 659 | 588 | 526 and 567 ms |
| 1 game at a time, as in the speed test | 444 and 443 | 1054 | 1038 | 506 and 517 ms |

In release the library reaches more visits per move than `medit` in both conditions, 2 % more alone and 12 % more when four games share the network, so the first diagnosis measured the debug assertions, and the loss at equal time is not a loss of throughput. The medians agree, 629 against 564 visits with four games at a time. The means of time include the first moves of each process, which waited up to 7 seconds for the network to load; without the moves over 600 ms, both engines took 504 to 514 ms.

A visit is not always an evaluation, since both engines keep the tree of earlier moves, so a third run of 8 games, 4 at a time, on the same build with counters added, logs in `logs/stage6-probe-4/`, counted the positions each side sent to its network. Each side has its own network thread, which merges the requests waiting when it starts a call. Over the first 17000 calls of each, the library sent 244282 positions in 32116 requests, 7.6 per request, and `medit` 217824 in 32629, 6.7 per request, since its batches stop at the first collision. Per move the library evaluated 504 positions and `medit` 451, 12 % more, the same gap as the visits; 28 % and 25 % of the visits of each engine needed no evaluation in their move. The threaded driver of the library spent 2.5 ms of each move routing, 38 µs per batch, and 2.0 ms resolving, and waited for the network the rest of the time. The library won 6 of these 8 games and 2 of 8 in each of the other two runs, 10 of 24 together, in line with the match.

The library thus loses at equal time while it evaluates more positions per move, so the gap lies in what a visit is worth under the settings of that match. Apart from the clock and the number of games at a time, they differ from those of the match at equal visits in one respect that changes the search: two threads, so two batches of 8 in flight in each search, where the match at equal visits had one. `medit` spreads its two batches by a virtual loss on every path; the library counts the visits in flight only in its exploration term (`docs/design/allocation.md`, packet semantics), a spread that cost at most a few points with one batch in flight, in D2 and the match at equal visits, and that no match has measured with two. It is one candidate: the matches at equal visits and at equal time differ by 6.5 points with intervals that overlap, so the library may simply be a few points weaker per visit, which 12 % more visits per move do not make up. The budgets differ too, 800 visits against 100000, and one path reads them: the packet limit, a thirty-second of the larger of the budget left after the kept tree and the visits of the root, is about 3000 visits at equal time, but at 800 visits it starts each search at 12 to 16 when the kept tree holds a few hundred visits and reaches 25 only at the end. It never bound the one batch of 8 of the match at equal visits. The stop when decided, the other path, is off by default. The runs above used the current working tree of the library, not the build of the match at equal time, which does not matter for throughput: routing and resolving take 4.5 ms of a 500 ms move.

#### Two Batches in Flight

Written before the runs. Two matches of the library against itself measure what a second batch in flight costs it, at equal visits, so the speed of the machine does not enter and both run at once. Arm A has two threads, two batches of 8 in flight as in the match at equal time; arm B has one thread, `threads=1`, a new option of the player of the library in `medit` that uses the first of the evaluators of the match. Both use PUCT at every node and keep their trees; the games use `--rule loose`, the rule under which the network trained, which differs from the default `chinese` only in allowing the self-capture of several stones. Logs in `logs/stage6-t1/` and `logs/stage6-t2/` of `medit`.

- T1, the second batch: `medit match --a 'mcts,interior=puct,candidates=0:checkpoints/go9' --b 'mcts,interior=puct,candidates=0,threads=1:checkpoints/go9' --games 100 --visits 800 --batch 8 --threads 2 --jobs 8 --rule loose --score-utility 0 --sgf logs/stage6-t1`.
- T2, the second batch with a virtual loss, which counts only if the second batch loses T1: The arm A of T1 with `loss=-1` after `interior=puct`, against the same arm B, with `--sgf logs/stage6-t2`.

Each match stops after its first 100 games if arm A scored at most 36 % or at least 64 %, about 2.8 standard errors from half, a bound strict enough that one look at half the games leaves the error of the final test near 5 %. Otherwise it plays 100 more games with `--seed 1` and the decision uses the 95 % interval of all 200. T1 finds that the second batch costs the library if the upper bound is below 50 %, or if the first 100 games stopped low, and that it costs at most a few points if the lower bound is at least 45 %, or if they stopped high. If it costs, T2 tests the virtual loss of `medit` as the repair: the repair passes if the lower bound of T2 is at least 45 %, and the match at equal time then runs again with `loss=-1`. If it does not cost, T2 is set aside and the gap at equal time stays with the per-visit gap of the match at equal visits.

After their first 100 games, T1 stood at 45.0 %, 45 wins, and T2 at 44.0 %, 44 wins, both inside the bounds of the early stop, so both play 100 more games with `--seed 1`, logs in `logs/stage6-t1b/` and `logs/stage6-t2b/`. A reading of the code while they ran found that the packet limit above caps the second batch of arm A early in each search, so T1 and T2 measure less than the two full batches of the match at equal time, where the limit never binds.

| Match | Games | Win Rate of Arm A | 95 % Interval |
|---|---|---|---|
| T1, two batches in flight against one | 200 | 43.0 % | 36.3 to 49.9 % |
| T2, two batches with a virtual loss against one | 200 | 48.0 % | 41.2 to 54.9 % |

The second 100 games gave 41 wins in T1 and 52 in T2. The upper bound of T1 is below 50 %, so by the rule the second batch in flight costs the library, about 7 points at equal visits even with the packet limit capping it early in each search. The virtual loss of `medit` does not pass as the repair, with a lower bound of 41.2 %, and T2 cannot be told apart from T1 at 200 games. What no match has measured is what two threads cost `medit` itself: if they cost it as much, the loss of T1 is the price of a second batch in flight, which both engines pay at equal time, and does not explain the gap there.

#### Two Threads on Each Side

Written before the runs, with the rule of T1 for stopping and deciding. Two more matches at equal visits run at once, with the settings of T1, logs in `logs/stage6-t5/` and `logs/stage6-ev3/` of `medit`:

- T5, what two threads cost `medit`: `medit` with two threads against `medit` with one, `match --a checkpoints/go9 --b checkpoints/go9/ --games 100 --visits 800 --batch 8 --threads 2 --jobs 8 --rule loose --score-utility 0 --sgf logs/stage6-t5`. The match cannot give one side of `medit` fewer threads, so it runs from a copy of `medit` outside its tree whose only change gives one evaluator to the side whose network path matches an environment variable, here the path with a trailing slash.
- EV3, the match at equal visits with the threads of the match at equal time: `medit match --a 'mcts,interior=puct,candidates=0:checkpoints/go9' --b checkpoints/go9 --games 100 --visits 800 --batch 8 --threads 2 --jobs 8 --rule loose --score-utility 0 --sgf logs/stage6-ev3`, on the build of T1.

If the upper bound of T5 is below 50 %, two threads cost `medit` too, and T1 and T5 compare as estimates. If the upper bound of EV3 is below 50 %, the library is weaker than `medit` per visit with two batches in flight, and repairs of the second batch come next; if its lower bound is at least 45 %, it is not, and the gap at equal time stays unexplained.

After their first 100 games, T5 stood at 42.0 % for two threads of `medit` and EV3 at 38.0 % for the library, both inside the bounds of the early stop, so both play 100 more games with `--seed 1`, logs in `logs/stage6-t5b/` and `logs/stage6-ev3b/`.

#### A Repair of the Second Batch

Written before its run, which starts while the second parts of T5 and EV3 play, and counts only if EV3 finds the library weaker, as D3 counted only if D2 lost. `medit` differs from the library with two batches in flight in two ways: a virtual loss on every path, which T2 tested alone, and a collision that ends its batch, where the library spills the visits that meet a request in flight to the other edges of the node, so that it always fills its batch (`docs/design/allocation.md`, packet semantics). EV3-R gives the library both: `loss=-1`, and, in a copy of the library outside its tree, a switch read from the environment variable `DIAG_STOP_ON_COLLISION` under which visits that meet a request in flight leave their packet at that node and at every ancestor, and the driver sends the batch as it stands. With the switch off, the tests of the library pass unchanged, and with it on too. An ignored test of that copy confirmed that the switch acts: on Othello with a uniform evaluator, 3 of 200 second batches of 8 routed while the first was in flight met a request, and 4 ended short. The command, from a copy of `medit` built against that copy of the library: `DIAG_STOP_ON_COLLISION=1 medit match --a 'mcts,interior=puct,candidates=0,loss=-1:checkpoints/go9' --b checkpoints/go9 --games 100 --visits 800 --batch 8 --threads 2 --jobs 8 --rule loose --score-utility 0 --sgf logs/stage6-ev3r`, with the stopping rule of T1. The repair passes if its lower bound is at least 45 %; then the library gets the switch as an option, and the match at equal time runs again with both.

| Match | Games | Win Rate of the Library | 95 % Interval |
|---|---|---|---|
| EV3, equal visits with two threads on each side | 200 | 43.0 % | 36.3 to 49.9 % |

The second 100 games of EV3 gave the library 48 wins. The upper bound is below 50 %, so by the rule the library is weaker than `medit` per visit with two batches in flight, and EV3-R counts. EV3-R stood at 48.0 % after its first 100 games, inside the bounds of the early stop, and plays 100 more with `--seed 1`, logs in `logs/stage6-ev3rb/`.

| Match | Games | Win Rate of Arm A | 95 % Interval |
|---|---|---|---|
| T5, two threads of `medit` against one | 200 | 45.0 % | 38.3 to 51.9 % |

The second 100 games of T5 gave two threads 48 wins. The upper bound is above 50 %, so the rule does not find that two threads cost `medit`; the estimate, 45.0 %, lies 2 points from the 43.0 % of T1, well within the noise of either. T1 and T5 cannot be told apart, and neither can EV3 and the match at equal visits with one thread, which also ran under the `chinese` rule rather than `loose`.

Written before its run, while the second part of EV3-R plays: EV3-L, the virtual loss alone, `medit match --a 'mcts,interior=puct,candidates=0,loss=-1:checkpoints/go9' --b checkpoints/go9 --games 100 --visits 800 --batch 8 --threads 2 --jobs 8 --rule loose --score-utility 0 --sgf logs/stage6-ev3l`, on the build of T1, with the stopping rule of T1. It counts only if EV3-R passes: if the lower bound of EV3-L is also at least 45 %, the virtual loss alone repairs the second batch and the library needs no switch for collisions.

| Match | Games | Win Rate of the Library | 95 % Interval |
|---|---|---|---|
| EV3-R, the virtual loss and the end of a batch at a collision | 200 | 46.5 % | 39.7 to 53.4 % |

The second 100 games of EV3-R gave the library 45 wins. The lower bound is below 45 %, so the repair does not pass, and it cannot be told apart from EV3. By its rule EV3-L is therefore set aside. That rule was written badly: it let EV3-L count only through EV3-R, so that the virtual loss alone could not pass where the two together failed. EV3-L plays on under its stopping rule, and its result is reported as a description; any use of it needs a match of its own, written before its run.

Counters in a copy of the library, logs in `logs/stage6-count-none/` and `logs/stage6-count--1/` of `medit`, showed afterwards what the switch of EV3-R did. Over 4 games against `medit` with the settings of EV3, without a virtual loss 7.3 % of the visits the library placed met a request in flight and spilled, and 3.0 % more were returned by a fresh leaf and spilled to its siblings; with `loss=-1` the two shares fell to 0.7 % and 0.3 %. The virtual loss already keeps a second batch off the paths in flight, so the switch of EV3-R almost never acted, EV3-R tested the virtual loss alone, and EV3-R and EV3-L are two runs of one setting rather than an ablation. EV3-L stopped after its first 100 games, 52 wins, 52.0 %, from 42.3 to 61.5 %, since the test below needs the machine idle; it was set aside, so stopping it early changes no decision.

#### Power of the Rule

Reading these matches together showed that the rule of play performance can rarely confirm parity. At 200 games, a lower bound of 45 % needs at least 104 wins, 52 %: an engine truly at 50 % passes about 31 % of the time, and one at 48 % about 14 %, while weaker needs at most 86 wins. Most matches between engines within a few points of each other therefore end in neither, as the match at equal visits, T2, EV3-R, and EV3-L did, and a repair that fully worked would still usually not pass. Gaps of 3 to 7 points between separate matches of 200 games are noise: the difference of two such rates has a standard error of about 5 points, and the matches of the D series, which predicted about 57 % at equal visits, met 48 %. Pooled after the fact, the library against `medit` at equal visits with packets of 8 scored 275 of 600 games over the match at equal visits, EV3, and EV3-R, 45.8 %, from about 41.9 to 49.8 %, and with the virtual loss alone 145 of 300 over EV3-R and EV3-L, 48.3 %.

Confirming parity at 80 % power needs about 800 games under that rule, or about 600 on average under a sequential test of 45 % against 50 %. The test below was specified before the run to measure the exit criterion with enough games to decide.

#### Sequential Test at Equal Time

The library with the virtual loss plays `medit` at equal time under the settings of the match at equal time, 500 ms per move, 2 threads each, 4 games at a time, on the build of T1, with nothing else running on the machine: `medit match --a 'mcts,interior=puct,candidates=0,loss=-1:checkpoints/go9' --b checkpoints/go9 --games 40 --visits 100000 --batch 8 --threads 2 --jobs 4 --move-time 500 --score-utility 0 --seed <n> --sgf logs/stage6-sprt/<n>`, in blocks of 40 games with seeds 1, 2, 3, and so on, so that each block opens differently and gives each engine 20 games with each color. After each block, the log-likelihood ratio of the wins and losses so far, for a rate of 50 % against 45 %, decides: at least ln 19, about 2.94, accepts 50 %, the library not weaker; at most −2.94 accepts 45 %, the library weaker by the margin of the rule; otherwise another block plays, up to 1000 games, after which the 95 % interval of all games decides by the rule of play performance. Both errors are about 5 %, and the expected length is about 590 games at either rate, fewer if the rate lies outside them. The rule of the match at equal time keeps its 200 games and its interval; this test reports beside it.

The first block produced 23 wins and 17 losses, a log-likelihood ratio of 0.80. The early failure rule changed at that point. The test resumed from the second block with the lower bound raised to ln(0.2/0.95), about −1.56, which accepts 45 % with an error of about 20 % for a library truly at 50 %, and the upper bound kept at 2.94. The change can only make the library fail sooner, so the result of the first block, which favored the library, cannot bias it toward passing. The second block, stopped after a few minutes to restart, was discarded unread, in `logs/stage6-sprt/2-aborted/`.

| Test | Games | Win Rate of the Library | 95 % Interval | Log-Likelihood Ratio |
|---|---|---|---|---|
| The library with the virtual loss against `medit` at equal time, sequential | 480 | 50.8 % | 46.4 to 55.3 % | 3.22 |

The test accepted 50 % after 12 blocks, 244 wins and 236 losses, its ratio crossing 2.94 in the last block after it had reached 2.21 in the eighth; it never came near the bound of failure, its lowest value −0.80 after the third block. The library won 97 of 240 games as Black and 147 of 240 as White. With a virtual loss of one loss per visit in flight, PUCT at every node, and two threads, the library is not weaker than `medit` at equal time by the 5 points that the test separates, and the lower bound of the interval of all 480 games, 46.4 %, also meets the rule of play performance. Since the library evaluates about 12 % more positions per move under these settings, 50.8 % leaves room for a small loss per visit that this test cannot see. The design question, whether the library should take the virtual loss or a different rule of spill, is the subject of `proposal-stage-6.md`.

#### Designs A and B on Othello Endgames

Step 2 of `proposal-stage-6.md`: the 1600 fresh endgames of the second stage, with 14 empty squares and the sharp static evaluator, PUCT at every node, packets of 8 with one, two, or four batches in flight against packets of 1, by the ignored test `experiment_two_batches` in `src/search/_flight_experiments.rs`. Design A is the virtual loss, `loss = -1`; design B is the new setting `Spill::Root` of the library, under which visits that meet a request in flight, and those a fresh leaf returns beyond the one it takes, stay counted in flight on their path until that request resolves and go back to the driver, which routes them again from the root. Differences are in points of optimal moves against packets of 1, with the p-value of the sign test.

| Budget | In Flight | Current Rule | A, Virtual Loss | B, Held on the Path |
|---|---|---|---|---|
| 256 | 1 | −0.6 (0.052) | −0.8 (0.035) | +0.1 (0.791) |
| 256 | 2 | −0.5 (0.256) | −1.8 (0.001) | −0.6 (0.108) |
| 256 | 4 | −1.9 (0.001) | −3.0 (< 0.001) | −1.0 (0.026) |
| 1024 | 1 | +0.2 (0.581) | −0.2 (0.664) | +0.1 (0.754) |
| 1024 | 2 | −0.2 (0.541) | −0.6 (0.143) | +0.1 (1.000) |
| 1024 | 4 | −0.6 (0.188) | −1.9 (< 0.001) | −0.1 (0.845) |

Packets of 1 played 80.7 and 83.2 % optimal moves. The harness does not see the loss that Go showed: with two batches in flight the current rule loses at most half a point. It does show that the virtual loss has a price here, up to 3 points with four batches in flight, so design A is no general improvement, while design B loses nothing against the current rule at any depth and the least of the three with four batches. By the order of the proposal, the harness cannot choose between A and B on the loss in Go, and one match in Go decides; B goes to that match, since it keeps values frozen, costs nothing here, and A already passed.

#### Sequential Test of Design B

Written before its run, with the rule of the sequential test above, its early failure at −1.56 included: the library with `spill=root`, a new option of the player of the library in `medit`, PUCT at every node, and no virtual loss, plays `medit` at equal time, `medit match --a 'mcts,interior=puct,candidates=0,spill=root:checkpoints/go9' --b checkpoints/go9 --games 40 --visits 100000 --batch 8 --threads 2 --jobs 4 --move-time 500 --score-utility 0 --seed <n> --sgf logs/stage6-sprt-b/<n>`, in blocks of 40 games with seeds 1, 2, 3, and so on, on a build of `medit` against the current working tree of the library, with nothing else running on the machine. If it accepts 50 %, design B closes the gap at equal time as design A did, without the price A pays on Othello, and the proposal recommends B; if it accepts 45 %, the virtual loss captures something that holding visits on their path does not, and A stays the candidate.

| Test | Games | Win Rate of the Library | 95 % Interval | Log-Likelihood Ratio |
|---|---|---|---|---|
| Design B, `spill=root`, against `medit` at equal time, sequential | 200 | 58.5 % | 51.6 to 65.1 % | 4.42 |

The test accepted 50 % after 5 blocks, 117 wins and 83 losses; its ratio never fell below 0.60. The library won 40 of 100 games as Black and 77 of 100 as White. Design B therefore closes the gap at equal time without a virtual loss and keeps values frozen. The lower bound of its interval lies above 50 %, which by the rule of play performance would make the library stronger than `medit` at equal time; since a sequential test stops when its ratio runs high, the rate and interval of its last block overstate the true rate somewhat, and the safe reading is not weaker, probably stronger. Design A reached 50.8 % over 480 games in the same setting, on an earlier build whose library differed from this one only in changes that leave every allocation as it was; the two tests were not run against each other, and the comparison between them is indicative only.

The same harness then ran the defaults of the library, tracking below a root of halving over 16 candidates, by the ignored test `experiment_two_batches_tracking`, with the current rule and design B. Packets of 1 played 81.9 and 85.3 % optimal moves at budgets 256 and 1024.

| Budget | In Flight | Current Rule | B, Held on the Path |
|---|---|---|---|
| 256 | 1 | +0.1 (1.000) | +0.1 (0.860) |
| 256 | 2 | −0.6 (0.268) | −0.8 (0.155) |
| 256 | 4 | −1.9 (0.001) | −1.6 (0.002) |
| 1024 | 1 | −0.1 (0.875) | −0.6 (0.154) |
| 1024 | 2 | −0.7 (0.215) | −1.1 (0.046) |
| 1024 | 4 | −1.1 (0.085) | −0.8 (0.201) |

Under tracking, B and the current rule lie within half a point of each other at every depth, in both directions, so on this harness B neither helps nor costs the default rule; whether it helps tracking in Go no match has measured.

#### Design B at Larger Packets

The second stage adopted lateral spill for packets up to 256 because it filled batches, by 14 to 250 %, without a significant change in accuracy (`experiments-stage-2.md`, lateral spill); the variant it rejected dropped the visits that children returned. Design B instead routes them again from the root, and had only run at packets of 8, so the ignored test `experiment_spill_packets` compared it with lateral spill at packets of 16, 32, and 64, with one and two batches in flight, under PUCT and under the defaults of the library, on the same 1600 endgames, and counted the states per batch. Differences are in points of optimal moves against packets of 1.

| Rule Below the Root | Budget | Packet and Batches in Flight | Lateral | B | Mean Batches |
|---|---|---|---|---|---|
| PUCT | 256 | 16 x 1 | −0.9 | −0.4 | 12.8 and 12.5 |
| PUCT | 256 | 32 x 2 | −3.1 | −1.9 | 24.4 and 19.1 |
| PUCT | 256 | 64 x 2 | −3.3 | −3.2 | 37.7 and 25.5 |
| PUCT | 1024 | 16 x 2 | −0.6 | −0.1 | 12.7 and 12.3 |
| PUCT | 1024 | 32 x 2 | −2.2 | −0.7 | 25.4 and 22.9 |
| PUCT | 1024 | 64 x 2 | −3.5 | −1.6 | 49.8 and 39.7 |
| Tracking | 256 | 32 x 2 | −3.1 | −2.0 | 22.0 and 17.8 |
| Tracking | 1024 | 16 x 1 | −0.4 | −0.8 | 13.0 and 12.4 |
| Tracking | 1024 | 32 x 2 | −2.1 | −1.2 | 25.7 and 21.2 |
| Tracking | 1024 | 64 x 2 | −3.9 | −2.0 | 45.9 and 33.5 |

The table shows ten of the 24 rows; the full output is in the test. Over all 24, B played more optimal moves than lateral spill in 21, by up to 1.9 points, as many in 1, and fewer in 2, both under tracking at packets of 16 with one batch in flight, by 0.2 and 0.4 points. Its batches were smaller in every row: by 1 to 11 % at packets of 16, 4 to 22 % at 32, and 10 to 32 % at 64. A variant that held only the visits meeting a request in flight, and spilled those a fresh leaf returned, matched B in accuracy, its batches at most 7 % larger, so the smaller batches come from collisions within a packet, not from fresh leaves; the variant was removed. Design B therefore trades batch size for accuracy at large packets, and the rule written before this run, B as the default only if its batches stay within about 10 % of those of lateral spill, keeps it an option.

The match of design B in Go ran before `placed_in_flight` was added, so held visits there counted as visits in flight for the stop when decided and for the completed visits of a root under halving. Neither acted in that match: the stop is off by default, and the root followed the rule of interior nodes. Its control is EV3, the current rule at equal visits with two threads on each side, 43.0 %, on a build whose allocations match those of the build of B under lateral spill; EV3 ran at equal visits rather than equal time.

## The Exit Gate under Held Visits

On 14 December 2026 `Spill::Root` became the default and sequential tests replaced matches of 200 games (`docs/verification.md`, play performance, sequential tests). The gate runs again under the new default: speed, then equal visits, then equal time.

### Speed

`medit speed --model checkpoints/go9` with its defaults, the settings of the corrected run, on a build of `medit` against the working tree with the new default and nothing else running.

| Threads | `medit` | Library | Ratio | Positions per Call, `medit` | Positions per Call, Library |
|---|---|---|---|---|---|
| 1 | 1591 | 1493 | 93.3 % | 7.95 | 7.86 |
| 2 | 1543 | 1571 | 103.4 % | 7.88 | 7.76 |
| 4 | 2205 | 2845 | 124.3 % | 5.71 | 7.57 |

At one thread the shortfall of 6.7 % exceeded the tolerance of 5 %, a fault to find by the rule. The paired ratios ran from 90.3 to 104.5 %, and `medit` itself from 1479 to 1605 visits per second over the run. Two diagnoses followed, on a build whose `medit speed` gained the option `--spill lateral|root` for the search of the library.

- With the evaluator of no cost, `--model uniform --device cpu`, the library reached 90365 to 96740 visits per second with held visits and 84826 to 93693 with lateral spill, in two alternating runs of 3 pairs each, with the same 4020 calls of 7.96 positions; uniform priors give no collisions at one thread, so this bounds the cost of routing without collisions only.
- With the network at one thread, the two settings ran back to back, 5 pairs each. Lateral spill reached 100.4 % of `medit`, and held visits 99.7 %. Held visits made 4066 calls of 7.86 positions where lateral spill made 4020 of 7.95, 1.1 % more calls, its one cost that does not vary between runs.

The shortfall of the first run therefore came from the device, which drifted by more than the tolerance within one invocation, and not from held visits, whose cost at one thread is about 1 %. By the letter of the rule the library is at least as fast at two and four threads and misses at one by 0.3 %, as lateral spill missed by 1.2 % in the corrected run. The logs are in `logs/stage6-speed-root/` of `medit`.

### Sequential Tests

Written before their runs, by the rule of sequential tests in `docs/verification.md`, with the script that ran the earlier sequential tests generalized to the bounds of each test.

- Equal visits, 50 % against 45 %: `medit match --a 'mcts,interior=puct,candidates=0,spill=root:checkpoints/go9' --b checkpoints/go9 --games 40 --visits 800 --batch 8 --threads 1 --jobs 8 --score-utility 0 --seed <n> --sgf logs/stage6-gate-visits/<n>`. It may run while the machine does other work, since equal visits does not depend on speed.
- Equal time, 55 % against 50 %: `medit match --a 'mcts,interior=puct,candidates=0,spill=root:checkpoints/go9' --b checkpoints/go9 --games 40 --visits 100000 --batch 8 --threads 2 --jobs 4 --move-time 500 --score-utility 0 --seed <n> --sgf logs/stage6-gate-time/<n>`, with nothing else running on the machine. Its seeds are 101, 102, and so on, so that its openings differ from those of the test of design B, which is not counted in this one.

| Test | Games | Win Rate of the Library | 95 % Interval | Log-Likelihood Ratio |
|---|---|---|---|---|
| Equal visits, held visits, 50 % against 45 % | 320 | 52.8 % | 47.3 to 58.2 % | 3.41 |

The test at equal visits accepted 50 % after 8 blocks, 169 wins and 151 losses, its ratio between 0.20 and 1.81 for the first seven blocks and crossing 2.94 with 27 wins in the eighth; it never came near the bound of failure. By the rule the library with held visits is not weaker than `medit` at equal visits, one thread each; the rate of a test that stops on a high block runs somewhat high. The logs are in `logs/stage6-gate-visits/` of `medit`.

| Test | Games | Win Rate of the Library | 95 % Interval | Log-Likelihood Ratio |
|---|---|---|---|---|
| Equal time, held visits, 55 % against 50 % | 160 | 62.5 % | 54.8 to 69.6 % | 3.21 |

The test at equal time accepted 55 % after 4 blocks, 100 wins and 60 losses, its ratio rising in every block. By the rule the library with held visits is stronger than `medit` at equal time, two threads each and 500 ms per move; with the test of design B before it, which accepted 50 % at 58.5 % over 200 games with other openings, the two give 217 wins of 360 games, 60.3 %. The logs are in `logs/stage6-gate-time/` of `medit`.

Under the new default the library therefore meets the exit gate of the sixth stage at equal visits and at equal time. Of speed it meets the letter at two and four threads and misses it at one by 0.3 %, inside the tolerance of 5 % within which a shortfall is no fault, the same reading as in the corrected run before the change, where it missed by 1.2 %.

