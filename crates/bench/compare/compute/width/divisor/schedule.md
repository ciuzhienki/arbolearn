# Scheduling Twelve Jobs

One machine must finish twelve jobs. All are available at time zero. Each action runs one remaining job to completion. Only player zero acts, including after each move. The cost of job j is its weight times the positive part of completion time minus due date. There are no setup costs or release delays, so waiting cannot reduce any cost.

## Instances and Scores

We adapt one generation class from the [OR-Library weighted tardiness benchmark](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/wtinfo.html) to a smaller problem. The smaller size allows an exact score for every first job. We generate fresh instances. The seed initializes the library generator. Draw twelve processing times uniformly from 1 through 100, then twelve weights from 1 through 10. For total processing time P, draw twelve due dates from zero through the integer part of 2P/5. All draws use uniform integer indices with rejection. This uses relative due date range .4 and tardiness factor .8. It models a queue with tight deadlines.

The label is the **negative** total weighted tardiness, with a specified first job and optimal continuation. Higher is better. Search earns the negative cost of each job at its completion, divided by 32,768. There is no discount. A leaf estimates only future costs and an empty queue pays zero. Every priority rule, search rule, and score comparison uses the same job data. The raw labels remain integers.

The total cost is at most 78,000. The job in position k finishes by time 100k and each weight at most ten. First choice has less room to affect the result. Move job j to the front of an optimal schedule. Its own cost cannot rise, and each job passed is delayed by at most the duration of j. Thus regret with optimal continuation is at most that duration times the sum of all other weights, at most 11,000 or about .336 in search units. Entire schedules after a forced start can have larger losses if continuation is suboptimal. Ties can leave no room to improve the first move.

## Dispatch and Search

The weak prior assigns equal weights. The informed prior uses weight divided by processing time, following weighted shortest processing time (WSPT). This favors high delay costs and short work. If all dates are zero, swapping adjacent jobs to put the larger ratio first cannot raise cost. Positive dates can reverse that preference. For example, take a job lasting one unit with weight ten and due date three, a job lasting two with weight nine and due date two, and ten unit jobs with unit weights and zero due dates. WSPT picks the first job. Switching the first two saves nine while leaving the same suffix.

A search starts with a fresh graph. Its key is the 12-bit mask of remaining jobs M. Elapsed time follows from the omitted jobs. Past costs stay on the path that incurred them. The action list starts in increasing job order and is shuffled with the complement of the play seed combined by exclusive OR with the mask of completed jobs. The direct decision Z takes the first highest prior in this list without evaluating a continuation. It costs one menu, zero root visits, and zero simulation moves.

For each evaluation the simulator draws two distinct available jobs uniformly and runs the one due earlier. The first draw wins ties. With one available job the simulator still requests the first index, then runs that job without a second draw. Copies use the play seed combined by exclusive OR with M and the copy index shifted left twelve bits. The single rollout uses copy zero. The richer evaluation averages copies zero through three. A given state gets the same streams across methods. This randomized dispatch rule is identical under both priors.

Each visit budget B permits at most B plus one evaluated rows including the root. A row with m remaining jobs costs m simulation moves per copy and 2m minus one index draws per copy. Rejected random words can add generator calls. A prior needs one division per available job when informed and no extra transitions. Moves count the jobs scheduled by rollouts. The elapsed search time also includes menu construction and tree operations.

## Independent Scoring

[The worker](jobs.rs) computes labels only on a scoring request. For each nonempty subset of remaining jobs it tries each job first and adds the best value of the smaller subset. There are 4,096 subsets and 24,576 candidate transitions. The single slot is zero. The description `J|seed|p:w:d,...|0:q,...,11:q` lists all triples and scores in job order. The ordered triples identify the instance independently of search and labels.

[The checker](schedule.py) regenerates the triples from the seed. It builds schedules from the end by prepending each unused job to an optimal suffix, then reconstructs and scores a witness for every forced start. It checks the full description including tied scores. The separate `wspt` calculation returns the direct informed action and each forced start's score after finishing in WSPT order with the same initial tie order. The direct schedule takes twelve placements after one sort. Computing all twelve alternatives for diagnosis uses 144 placements. These scores require no exact labels. They measure the executable continuation separately from first move quality with optimal continuation.

Run `python3 -BS crates/bench/compare/compute/width/divisor/schedule.py` for an offline check against complete enumeration of six jobs, the maximum cost, priority reversal, tie order, and invalid descriptions. The worker tests also check that two histories with different costs can share future value.
