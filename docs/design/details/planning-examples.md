# Rust Examples for Policy Evaluation and Search

Each example is independent. Use the default `rl` and `search` features and put the code inside a function returning `Result<(), Box<dyn std::error::Error>>` with `Ok(())` at the end. See [how the backups agree](../equivalence.md#one-expansion-across-backends) and [how to choose a planner](../planning.md#pick-the-smallest-interface).

## Read a Policy Before Search

The [root prior](../equivalence.md#play-the-root-prior) gives a baseline before visiting any branch. A table values action `'a'` at 4 and the unobserved `'b'` at zero. With epsilon 0.5 the teacher assigns `'a'` probability 0.75. The actor always plays the mode. The collector records the probability of the executed action separately from the teaching policy.

```rust
use arbolearn::{
    rl::{Discrete, Policy, control::{Collector, QTable, ValuePolicy}, planning::LeafProposal},
    rng::Rng,
    root::{Rule, Selection},
};

let mut q = QTable::default();
q.set(0, 'a', 4.)?;
let teacher = ValuePolicy::new(&q, Rule::EpsilonGreedy(0.5));
let prior = LeafProposal::new(teacher).with_selection(Selection::Mode);
let mut actor = Collector::new(prior);
let choice = actor.act(&Discrete::new(0, ['a', 'b']), &mut Rng::new(7))?;
assert_eq!(choice.action, 'a');
assert_eq!(choice.info.probability, 1.);
assert_eq!(choice.info.targets.policy, [('a', 0.75), ('b', 0.25)]);
assert_eq!(choice.info.targets.value, Some(3.));
```

## Score a Finite Model

Action 0 returns to the start half the time and otherwise ends with a reward of 1. The continuation at the start is 1 and the discount is 0.5, so the expected Q is `0.5 × (0 + 0.5 × 1) + 0.5 × 1 = 0.75`. Action 2 pays 0.625 and ends. Slot 1 is unavailable. The observation lists the actions in reverse order.

```rust
use arbolearn::rl::{
    Discrete,
    control::{Scorer, ValuePolicy},
    mdp::{Branch, Mdp},
    planning::{FiniteModel, OneStep, Planner},
};
use arbolearn::{root::Rule, search::Noise};
use std::num::NonZeroU32;

let task = Mdp::new(0, vec![
    vec![
        vec![Branch::new(0.5, 0, 0.), Branch::new(0.5, 1, 1.)],
        vec![],
        vec![Branch::new(1., 1, 0.625)],
    ],
    vec![vec![]; 3],
])?;
let start = Discrete::new(0, [2, 0]);
let leaf = [1., 0.];
let mut exact = task.lookahead(0.5, 1, Rule::Argmax, Some(&leaf))?;
let expected = exact.source.scores(&[&start])?;
assert_eq!(expected[0].values, [(2, 0.625), (0, 0.75)]);
for &(action, q) in &expected[0].values {
    assert_eq!(task.action_value(start.state, action, 0.5, &leaf)?, q);
}

let mut graph = FiniteModel::new(&task, 0.5, Some(&leaf))?;
assert_eq!(graph.scores(&[&start])?, expected);
let mut direct = ValuePolicy::new(&graph, Rule::Argmax);
assert_eq!(direct.targets(&[&start])?, exact.targets(&[&start])?);
assert_eq!(OneStep::new(&mut graph).values(&[&start])?, expected);

let mut planner = Planner::new(graph, 2);
planner.spec.noise = Noise::Zero;
let mut scores = planner.recurrent()
    .with_horizon(NonZeroU32::MIN)
    .revalued(Rule::GREEDY, 7);
assert_eq!(scores.scores(&[&start])?, expected);
```

The [compiled scorer](../../../src/rl/planning/finite/_scores.rs) reads the chance expectation directly. Each of the two visits in this fresh tree covers a different action. The one-edge horizon stops at the chance prediction for action 0. A different allocation could leave an action unvisited, in which case `revalued` would reject the row. The [finite model tests](../../../src/rl/mdp/_lookahead/_tests.rs) also compare several rules with a longer continuation.

## Compare a Single Step with a Longer Search

The simulator pays 1 and the critic estimates the successor by its state number. From state 2, moving left gives `1 + 0.9 × 1` and moving right gives `1 + 0.9 × 3`. After [scoring both moves](../equivalence.md#start-without-a-tree), give the same model to a planner with a four-edge horizon.

```rust
use arbolearn::rl::{Discrete, Step, planning::{Deterministic, OneStep, Planner}};
use arbolearn::search::Noise;
use std::num::NonZeroU32;

let obs = Discrete::new(2, [-1, 1]);
let mut model = Deterministic::new(
    0.9,
    |s: &i32, a: i32| Ok::<_, ()>(Step::new(Discrete::new(s + a, [-1, 1]), 1.0)),
    |obs| f64::from(obs.state),
)?;
let values = OneStep::new(&mut model).values(&[&obs])?;
assert_eq!(values[0].greedy(), Some(1));

let mut planner = Planner::new(model, 32);
planner.spec.noise = Noise::Zero;
let mut policy = planner.recurrent().with_horizon(NonZeroU32::new(4).unwrap());
let choice = arbolearn::rl::Policy::act(&mut policy, &obs, &mut arbolearn::rng::Rng::new(7))?;
assert!(obs.actions.contains(&choice.action));
```

## Use a Table for the Continuation

The [deterministic step](../planning.md#plan-from-a-simulator) pays −1 until the next state reaches 2. At that point the final reward is 4. Only live successors need the table.

```rust
use arbolearn::rl::{Discrete, Policy, Step, control::QTable, planning::{Deterministic, Planner}};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;

let mut table = QTable::<i32, i32>::default();
table.set(1, 1, 4.0)?;
let step = |s: &i32, a: i32| -> Result<_, &'static str> {
    let next = s.checked_add(a).ok_or("overflow")?;
    Ok(if next >= 2 {
        Step::terminal(Discrete::new(next, []), 4.0)
    } else {
        Step::new(Discrete::new(next, [-1, 1]), -1.0)
    })
};
let model = Deterministic::new(0.95, step, |obs| table.greedy_value(obs).unwrap_or_default())?;
let mut planner = Planner::new(model, 32);
planner.spec.noise = Noise::Zero;
let choice = planner.recurrent().act(&Discrete::new(0, [-1, 1]), &mut Rng::new(42))?;
assert_eq!(choice.action, 1);
```

## Evaluate an Unvisited Move

A single visit cannot cover all three moves. Use [a separate critic](../planning.md#value-a-partial-root) to answer a recorded query even if the visited policy gives that move zero probability.

```rust
use arbolearn::rl::{ActionEvaluator, ActionQuery, Discrete, control::QTable,
    planning::{ActionValues, Planner}};
use arbolearn::root::Rule;
use arbolearn::search::Noise;

let obs = Discrete::new(1u8, [3u8, 1, 2]);
let mut planner = Planner::new(ActionValues::new(|_: &u8, a: u8| f64::from(a)), 1)
    .with_rule(Rule::Visits);
planner.spec.noise = Noise::Zero;
let mut critic = QTable::default();
critic.set(1, 2, -2.)?;
let mut target = planner.recurrent().with_critic(&critic);
let query = ActionQuery { observation: &obs, action: Some(&2), seed: 5 };
let estimate = target.evaluate_actions(&[query])?[0];
assert_eq!(estimate.q, -2.);
```

## Solve a Cycle with a Fixed Prior

Both actions return to the same state. The prior favors action 0 by a factor of three. The reward advantage of action 1 contributes a factor of `exp(ln(3) × 1) = 3`, making the updated probabilities equal. The [regularized backup](../equivalence.md#stabilize-the-value-backup) includes the price of the change in its value.

```rust
use arbolearn::rl::{Discrete, control::ActionPrior, mdp::{Branch, Mdp}};
use arbolearn::root::{PriorUpdate, PriorValue};

let model = Mdp::new(0, vec![vec![
    vec![Branch::new(1., 0, 0.)],
    vec![Branch::new(1., 0, 1.)],
]])?;
let update = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
let rule = ActionPrior::new(update, |_: &Discrete<usize, usize>, a: &usize| {
    if *a == 0 { 3. } else { 1. }
});
let mut plan = model.iterate(0.5, 1e-11, 64, rule)?;
let view = Discrete::new(0, [1, 0]);
let label = plan.policy.targets(&[&view])?.remove(0);
assert!((label.policy[0].1 - 0.5).abs() < 1e-12);
assert!((label.value.unwrap() - 2. * 1.5_f64.ln() / 3_f64.ln()).abs() < 2e-11);
```
