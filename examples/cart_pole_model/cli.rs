//! Parse the experiment before fitting any model or generating held-out starts.

use super::*;
use budget::diagnosis::{self, tail};
use tail::motion::{
    self,
    feedback::{self, GuardStudy, Trace},
};

const USAGE: &str = "\
cart_pole_model [OPTION]
  no option         compare fitted controllers on the original ten seeds
  --confirm         evaluate the original selection rule on 32 held-out fits
  --budget-gate     select search budgets on paired validation episodes
  --budget          intervene on the dynamics, leaf policy and position data
  --budget-replay   repeat those interventions on the historical evaluation set
  --budget-position swap only the coefficients involving position or their complement
  --budget-trace    check return errors and reconstruct search values on fixed paths
  --budget-cross    exchange two independent leaf fits on the same search paths
  --cross-confirm   repeat the exchange on independent fits and episode starts
  --budget-depth    separate path length from the number of simulations
  --budget-lambda   vary the weight on deeper returns with both leaf models
  --budget-guide    intervene on priors at the root or inside the tree
  --budget-curve    double the budget from 2 through 512 with and without guidance
  --budget-tail     diagnose the drop from 256 to 512 on the same states
  --budget-votes TRAIN START VISITS TRIALS [ROWS]  vote at five budgets with ROWS training steps (default 8192)
  --budget-dynamics TRAIN START VISITS TRIALS ROWS  test constraints on the learned transitions
  --consensus-trace TRAIN START VISITS TRIALS ROWS [taper WIDTH] [budgets]  compare the median across depths, leaf estimates or visits
    use budgets to compare median decisions at half and full budget and inspect the first disagreement
  --horizon-trace TRAIN START VISITS TRIALS ROWS DEPTH  cross limited and full reads of one tree
  --decay-trace TRAIN START VISITS TRIALS ROWS LAMBDA [DEPTH]  cross two guarded policies at half and full budget
  --guard-trace TRAIN START VISITS TRIALS ROWS  replay a survival witness in the real simulator
  --recovery-rebase TRAIN START VISITS TRIALS ROWS  recheck a surviving search line after each push
  --recovery-rollout TRAIN START VISITS TRIALS ROWS  require a full rollout before overriding search
  --recovery-follow TRAIN START VISITS TRIALS ROWS  test one feedback continuation per push
  --recovery-cost TRAIN START VISITS TRIALS ROWS  test stage costs with the quadratic leaf
  --recovery-decay TRAIN START VISITS TRIALS ROWS  vary the return weight after prior coverage
  --recovery-taper TRAIN START VISITS TRIALS ROWS  vary the high-cost tail under a fixed median readout
  --recovery-consensus TRAIN START VISITS TRIALS ROWS  compare the worst and median regret over three read depths
  --recovery-horizon TRAIN START VISITS TRIALS ROWS  limit the backup on a fully searched tree
  --recovery-select TRAIN START VISITS TRIALS ROWS  cross the readout with a bounded survival check
  --recovery-read TRAIN START VISITS TRIALS ROWS  hold the planner fixed and vary the tree readout
  --recovery-leaf TRAIN START VISITS TRIALS ROWS  compare bounded values for the same local cost
  --recovery-plan TRAIN START VISITS TRIALS ROWS  test whether to keep a proven continuation
  --recovery-risk TRAIN START VISITS TRIALS ROWS  trigger checks by the fitted stabilization cost
  --recovery-guard TRAIN START VISITS TRIALS ROWS  verify short forced failures using the searched tree
  --recovery-trace TRAIN START VISITS TRIALS ROWS  swap budgets after the first disagreement on wider starts
  --budget-recovery TRAIN START VISITS TRIALS ROWS  repeat the feedback comparison on wider starts
  --budget-feedback TRAIN START VISITS TRIALS ROWS  use a learned quadratic controller at the root and leaves
  --budget-components TRAIN START VISITS TRIALS ROWS  isolate model and search changes
  --budget-increase TRAIN START VISITS TRIALS [ROWS]  switch from VISITS/4 to VISITS
  --budget-vote-trace TRAIN START VISITS TRIALS [ROWS]  switch at the first disagreement
  --budget-vote-study TRAIN START VISITS TRIALS [ROWS]  compare vote rules on paired starts
  --budget-prefix [TRAIN START]  replay shorter returns on the original 512-visit trees
  --budget-tail-confirm   compare a fixed horizon against full search through 1024 visits
  --split-priors    test a fixed pair of root and interior temperatures on new data
  --guide-confirm   repeat the prior comparison on a new set of fits and starts
  --budget-rules    change the allocation rule with models held fixed
  --budget-boundary move the outer training trajectories closer to the rails
  --budget-check    repeat the boundary experiment on new seeds
  --budget-scale    change the penalty on position or the survival value at leaves
  --budget-verify   repeat the leaf sensitivity study on a second set of seeds
  --hidden          learn to plan from only position, angle and previous actions
  --hidden-confirm  repeat the partial observation study on 32 held-out fits";

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mode = args.next();
    let recovery = mode.as_deref().and_then(GuardStudy::parse);
    if let Some(name) = mode.as_deref()
        && (recovery.is_some()
            || matches!(
                name,
                "--budget-votes"
                    | "--budget-vote-study"
                    | "--budget-vote-trace"
                    | "--budget-increase"
                    | "--budget-components"
                    | "--budget-dynamics"
                    | "--budget-feedback"
                    | "--budget-recovery"
                    | "--recovery-trace"
                    | "--decay-trace"
                    | "--horizon-trace"
                    | "--consensus-trace"
                    | "--guard-trace"
            ))
    {
        let mut arg = || args.next().ok_or(USAGE);
        let train = arg()?.parse()?;
        let start = arg()?.parse()?;
        let visits = arg()?.parse()?;
        let trials = arg()?.parse()?;
        let rows = match args.next() {
            Some(n) => n.parse()?,
            None if matches!(
                name,
                "--budget-votes"
                    | "--budget-vote-study"
                    | "--budget-vote-trace"
                    | "--budget-increase"
            ) =>
            {
                8192
            }
            None => return Err(USAGE.into()),
        };
        let study = match name {
            "--horizon-trace" => Some(Trace::Horizon(args.next().ok_or(USAGE)?.parse()?)),
            "--decay-trace" => Some(Trace::Decay(
                args.next().ok_or(USAGE)?.parse()?,
                args.next().map(|x| x.parse()).transpose()?,
            )),
            "--recovery-trace" => Some(Trace::Visits),
            "--guard-trace" => Some(Trace::Guard),
            "--consensus-trace" => {
                let mut next = args.next();
                let taper = if next.as_deref() == Some("taper") {
                    let width = args.next().ok_or(USAGE)?.parse()?;
                    next = args.next();
                    Some(width)
                } else {
                    None
                };
                let budgets = match next.as_deref() {
                    Some("budgets") => true,
                    None => false,
                    _ => return Err(USAGE.into()),
                };
                Some(Trace::Consensus { taper, budgets })
            }
            _ => None,
        };
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        let panel = feedback::Panel {
            train,
            start,
            budget: visits,
            trials,
            steps: rows,
        };
        if let Some(study) = study {
            return feedback::trace(panel, study);
        }
        if let Some(study) = recovery {
            return feedback::guard(panel, study);
        }
        if matches!(name, "--budget-feedback" | "--budget-recovery") {
            return feedback::run(panel, name == "--budget-recovery");
        }
        if name == "--budget-dynamics" {
            return motion::run(train, start, visits, trials, rows);
        }
        if name == "--budget-components" {
            return tail::components(train, start, visits, trials, rows);
        }
        if matches!(name, "--budget-vote-trace" | "--budget-increase") {
            return tail::votes::trace(
                train,
                start,
                visits,
                trials,
                rows,
                name == "--budget-increase",
            );
        }
        if name == "--budget-vote-study" {
            return tail::votes::study(train, start, visits, trials, rows);
        }
        return tail::votes::run(train, start, visits, trials, rows);
    }
    if mode.as_deref() == Some("--budget-prefix") {
        let panel = match (args.next(), args.next(), args.next()) {
            (None, None, None) => None,
            (Some(train), Some(start), None) => Some((train.parse()?, start.parse()?)),
            _ => return Err(USAGE.into()),
        };
        return tail::prefix(panel);
    }
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    match mode.as_deref() {
        None => compare(&SEEDS, 7123, 32, 81991),
        Some("--confirm") => compare(&(1000..1032).collect::<Vec<_>>(), 81173, 64, 91517),
        Some("--budget") => budget::run(false),
        Some("--budget-gate") => validation::run(),
        Some("--budget-replay") => budget::run(true),
        Some("--budget-position") => budget::positions(),
        Some("--budget-trace") => diagnosis::run(),
        Some("--budget-cross") => diagnosis::cross::run(false),
        Some("--cross-confirm") => diagnosis::cross::run(true),
        Some("--budget-depth") => budget::depth(),
        Some("--budget-rules") => budget::rules(),
        Some("--budget-lambda") => budget::traces(),
        Some("--budget-guide") => budget::priors(false),
        Some("--budget-curve") => budget::curve(),
        Some("--budget-tail") => tail::run(),
        Some("--budget-tail-confirm") => budget::tail_confirm(),
        Some("--split-priors") => budget::split_priors(),
        Some("--guide-confirm") => budget::priors(true),
        Some("--budget-boundary") => budget::boundaries(false),
        Some("--budget-check") => budget::boundaries(true),
        Some("--budget-scale") => budget::sensitivity(false),
        Some("--budget-verify") => budget::sensitivity(true),
        Some("--hidden") => hidden::run(false),
        Some("--hidden-confirm") => hidden::run(true),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

#[test]
fn incomplete_or_ambiguous_panels_fail_before_training() {
    for command in [
        "--unknown",
        "--budget-prefix 5",
        "--confirm 18",
        "--recovery-guard 1 2 32 1",
        "--decay-trace 1 2 32 1 128",
        "--horizon-trace 1 2 32 1 128 0",
        "--consensus-trace 1 2 32 1 128 taper",
        "--consensus-trace 1 2 32 1 128 budgets taper 4",
    ] {
        assert!(run(command.split_whitespace().map(String::from)).is_err());
    }
}
